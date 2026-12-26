#!/usr/bin/env python3
"""
Flash OCR v4.3 (FlashRepSVTRv43):
- Đột phá: Giữ nguyên độ phân giải ngang T = W / 4 (bỏ avg_pool2d(1, 2) ở svtr_encoder)
  → tăng gấp 2 lần số bước CTC (VNOnDB: 52 -> 105 bước, VietHTR/UIT: 64-71 -> 128-142 bước).
- Tương thích 100% trọng số với flash_v4.2_best.pt (0 tham số mới, giữ nguyên 4.63M params).
"""

import sys
from pathlib import Path
from typing import Dict, Tuple, Union

import torch
import torch.nn as nn

FLASH_V4_DIR = Path(__file__).resolve().parent.parent / "flash_v4"
FLASH_V42_DIR = Path(__file__).resolve().parent.parent / "flash_v4_2"
for p in (FLASH_V4_DIR, FLASH_V42_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from model import EncoderWithSVTR, RepSVTREncoder, _reparameterize_module
from model_v42 import SemanticGuidanceModule


class EncoderWithSVTRHighRes(EncoderWithSVTR):
    """Same weights as EncoderWithSVTR, but only pools height (3 -> 1) and preserves width (W/4)."""

    def pool_h_2(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=2, keepdim=True)


class FlashRepSVTRv43(nn.Module):
    """
    Input : [B, 3, 48, W] normalized (x - 0.5) / 0.5
    Output: [T, B, num_classes] with T = W // 4
    """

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
        self.svtr_encoder = EncoderWithSVTRHighRes(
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
        feat = self.encoder(x)          # [B, 384, 3, W/4]
        feat = self.svtr_encoder(feat)  # [B, 256, 1, W/4]
        seq = feat.flatten(2).permute(2, 0, 1).contiguous()  # [W/4, B, 256]
        logits = self.fc(seq)           # [W/4, B, num_classes]
        if return_sgm and self.sgm is not None:
            l2r, r2l = self.sgm(seq)
            return logits, l2r, r2l
        return logits

    def load_from_v42_checkpoint(self, ckpt_path: Union[str, Path], use_ema: bool = True, verbose: bool = True) -> Dict:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        src_sd = ckpt.get("ema_state_dict") if (use_ema and "ema_state_dict" in ckpt) else ckpt.get("model_state_dict", ckpt)
        dst_sd = self.state_dict()
        loaded = 0
        for k, v in src_sd.items():
            if k in dst_sd and tuple(dst_sd[k].shape) == tuple(v.shape):
                dst_sd[k] = v.clone()
                loaded += 1
        self.load_state_dict(dst_sd, strict=True)
        info = {"loaded_keys": loaded, "total_keys": len(dst_sd), "num_classes": self.num_classes}
        if verbose:
            print(f"[load_from_v42_checkpoint] {info}", flush=True)
        return info

    def strip_sgm_and_reparameterize(self) -> "FlashRepSVTRv43":
        self.eval()
        self.sgm = None
        self.use_sgm = False
        _reparameterize_module(self.encoder)
        _reparameterize_module(self.svtr_encoder)
        return self
