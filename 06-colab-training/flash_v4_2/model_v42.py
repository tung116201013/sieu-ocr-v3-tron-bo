#!/usr/bin/env python3
"""
Kiến trúc Flash OCR v4.2 (FlashRepSVTR + SGM training-only + mở rộng vocab 265 ký tự).
- Kế thừa 100% trọng số từ flash_v4.1_best.pt (copy nguyên 230 ký tự đầu của fc, chỉ init phần ký hiệu toán mới).
- Tích hợp nhánh SGM (Semantic Guidance Module — tham khảo Topdu/OpenOCR SVTRv2 ICCV 2025):
  chỉ dùng lúc huấn luyện (trả về logits_ctc + logits_sgm_l2r + logits_sgm_r2l),
  cắt bỏ hoàn toàn lúc suy luận / export ONNX nên KHÔNG tốn thêm dung lượng hay tốc độ.
"""

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

FLASH_V4_DIR = Path(__file__).resolve().parent.parent / "flash_v4"
if str(FLASH_V4_DIR) not in sys.path:
    sys.path.insert(0, str(FLASH_V4_DIR))

from model import EncoderWithSVTR, FlashRepSVTR, RepSVTREncoder, _reparameterize_module


class SemanticGuidanceModule(nn.Module):
    """
    Lightweight Semantic Guidance Module (SGM) for CTC training.
    Predicts left-to-right and right-to-left shifted character context from visual sequence
    so the SVTR neck learns Vietnamese syllable/diacritic linguistic dependencies.
    Completely discarded during ONNX export & inference.
    """

    def __init__(self, in_dim: int = 256, num_classes: int = 265, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.proj_l2r = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1, groups=4, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, num_classes, kernel_size=1),
        )
        self.proj_r2l = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1, groups=4, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, num_classes, kernel_size=1),
        )

    def forward(self, seq_tbc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # seq_tbc: [T, B, C] -> [B, C, T]
        x = seq_tbc.permute(1, 2, 0).contiguous()
        # Shift left/right by 1 frame to force contextual prediction
        x_left = F.pad(x[:, :, :-1], (1, 0))
        x_right = F.pad(x[:, :, 1:], (0, 1))
        l2r = self.proj_l2r(x_left).permute(2, 0, 1).contiguous()   # [T, B, V]
        r2l = self.proj_r2l(x_right).permute(2, 0, 1).contiguous()  # [T, B, V]
        return l2r, r2l


class FlashRepSVTRv42(nn.Module):
    def __init__(
        self,
        num_classes: int = 270,
        in_channels: int = 3,
        use_sgm: bool = True,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.1,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.use_sgm = use_sgm
        self.encoder = RepSVTREncoder(in_channels=in_channels)
        self.svtr_encoder = EncoderWithSVTR(
            in_channels=384,
            dims=256,
            depth=2,
            hidden_dims=256,
            use_guide=False,
            num_heads=8,
            qkv_bias=True,
            mlp_ratio=2.0,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path=drop_path,
            kernel_size=[1, 3],
            use_pool=True,
        )
        self.fc = nn.Linear(256, num_classes)
        self.sgm = SemanticGuidanceModule(256, num_classes) if use_sgm else None

    def forward(
        self,
        x: torch.Tensor,
        return_sgm: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        feat = self.encoder(x)              # [B, 384, 3, W/4]
        feat = self.svtr_encoder(feat)      # [B, 256, 1, W/8]
        seq = feat.flatten(2).permute(2, 0, 1).contiguous()  # [T, B, 256]
        logits = self.fc(seq)               # [T, B, num_classes]
        if return_sgm and self.sgm is not None:
            l2r, r2l = self.sgm(seq)
            return logits, l2r, r2l
        return logits

    def load_from_v41_checkpoint(self, ckpt_path: Union[str, Path], use_ema: bool = True, verbose: bool = True) -> Dict:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        src_sd = ckpt.get("ema_state_dict") if (use_ema and "ema_state_dict" in ckpt) else ckpt.get("model_state_dict", ckpt)

        dst_sd = self.state_dict()
        loaded = 0
        for k, v in src_sd.items():
            if k in ("fc.weight", "fc.bias"):
                continue
            if k in dst_sd and tuple(dst_sd[k].shape) == tuple(v.shape):
                dst_sd[k] = v.clone()
                loaded += 1

        # Copy existing vocab rows (e.g., 230) into expanded fc (e.g., 270)
        old_w = src_sd.get("fc.weight")
        old_b = src_sd.get("fc.bias")
        copied_classes = 0
        if old_w is not None and old_b is not None:
            n_copy = min(old_w.shape[0], self.fc.weight.shape[0])
            dst_sd["fc.weight"][:n_copy] = old_w[:n_copy].clone()
            dst_sd["fc.bias"][:n_copy] = old_b[:n_copy].clone()
            copied_classes = n_copy

        self.load_state_dict(dst_sd, strict=True)
        info = {
            "loaded_backbone_neck_keys": loaded,
            "copied_fc_classes": copied_classes,
            "new_total_classes": self.num_classes,
            "added_classes": self.num_classes - copied_classes,
        }
        if verbose:
            print(f"[load_from_v41_checkpoint] {info}")
        return info

    def strip_sgm_and_reparameterize(self) -> "FlashRepSVTRv42":
        """Remove training-only SGM branch and fuse RepViT Conv+BN for ONNX export."""
        self.eval()
        self.sgm = None
        self.use_sgm = False
        _reparameterize_module(self.encoder)
        _reparameterize_module(self.svtr_encoder)
        return self


if __name__ == "__main__":
    vocab_n = len([l for l in Path("05-models/flash_v4.2_vocab.txt").read_text(encoding="utf-8").splitlines() if l])
    m = FlashRepSVTRv42(num_classes=vocab_n, use_sgm=True)
    v41_ckpt = Path("/home/antigravity/flash_v4_train/export/flash_v4.1_best.pt")
    if v41_ckpt.exists():
        m.load_from_v41_checkpoint(v41_ckpt, use_ema=True)
    x = torch.randn(2, 3, 48, 320)
    logits, l2r, r2l = m(x, return_sgm=True)
    print("Train forward:", tuple(logits.shape), tuple(l2r.shape), tuple(r2l.shape))
    m.eval()
    with torch.no_grad():
        ref = m(x)
    m.strip_sgm_and_reparameterize()
    with torch.no_grad():
        out = m(x)
    diff = float((ref - out).abs().max().item())
    n_params = sum(p.numel() for p in m.parameters())
    print(f"Inference params: {n_params/1e6:.3f}M | reparam max_diff: {diff:.3e}")
