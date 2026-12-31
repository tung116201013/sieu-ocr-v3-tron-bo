#!/usr/bin/env python3
"""
Flash OCR v7.0 (FlashRepSVTRv7):
Tổng hợp các kỹ thuật đột phá nhất từ 60 bài báo khoa học (2020-2026) để giảm sâu lỗi dấu thanh tiếng Việt,
giữ nguyên 100% trọng số warm-start từ Flash v6.0 (~9.4 MB INT8 ONNX, chạy mượt trên trình duyệt WASM):

1. HighFreqStemBoost (< 0.03 MB, NeuroInk 2612.01648):
   Nhánh lọc cao tần DWConv 3x3 Zero-Conv ngay đầu vào để giữ sắc nét dấu nặng (.), hỏi (?), ngã (~) trên ảnh nhỏ/mờ.
2. HorizontalFRM3Strip (+0.35 MB, SVTRv2 2411.15858):
   Căn chỉnh lệch cột ngang trên tensor 3 tầng [B, 384, 3, W/4] ngay trước ZoneAwareHeightPool,
   kéo dấu thanh bị xiên ở chữ nghiêng/viết tay thẳng hàng với thân nguyên âm. Zero-Conv chuẩn ControlNet!
3. Training-Only Powerhouses (+0.00 MB ONNX, cắt bỏ hoàn toàn khi export):
   - GTC-NRTR Lightweight Attention Decoder (PP-OCRv5 2507.05595, GTC 2002.01276): dẫn hướng encoder 2 chiều.
   - DCTC Loss (2308.08806): Closed-form MAP Self-Distillation trực tiếp từ gradient CTC từng frame.
   - 2D-SGM (SVTRv2 2411.15858) + Auxiliary Tone-Head (8 lớp thanh điệu).
   - KD-LTR Clean-vs-Degraded Feature Alignment (2308.02770): đồng bộ đặc trưng ảnh mờ với ảnh nét ưu tiên tầng dấu.
"""

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

FLASH_V4_DIR = Path(__file__).resolve().parent.parent / "flash_v4"
FLASH_V42_DIR = Path(__file__).resolve().parent.parent / "flash_v4_2"
FLASH_V43_DIR = Path(__file__).resolve().parent.parent / "flash_v4_3"
FLASH_V60_DIR = Path(__file__).resolve().parent.parent / "flash_v6_0"
for p in (FLASH_V4_DIR, FLASH_V42_DIR, FLASH_V43_DIR, FLASH_V60_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from model import EncoderWithSVTR, RepSVTREncoder, _reparameterize_module
from model_v42 import SemanticGuidanceModule
from model_v60 import LocalDiacriticConv, ZoneAwareHeightPool


class HighFreqStemBoost(nn.Module):
    """Nhánh lọc cao tần Zero-Conv (<0.03 MB) tăng cường nét chấm/dấu thanh ngay ở ảnh đầu vào H=48."""

    def __init__(self, channels: int = 3):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=True)
        self.act = nn.GELU()
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        # Zero-Conv (ControlNet pattern): Epoch 0 lệch 0.00000000, học ngay từ bước 1
        nn.init.zeros_(self.pw.weight)
        nn.init.zeros_(self.pw.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw(self.act(self.dw(x)))


class HorizontalFRM3Strip(nn.Module):
    """
    SVTRv2-inspired Horizontal Feature Rearranging trên 3 dải dọc [B, 384, 3, W/4]:
    Mỗi dải (Trên = dấu sắc/huyền/hỏi/ngã/mũ, Giữa = thân chữ, Dưới = dấu nặng) tự trượt/gom ngang
    bằng DWConv(1, 5) + Cross-Strip Mix (3, 1) trước khi vào ZoneAwareHeightPool.
    Zero-Conv: tại Epoch 0 khớp 100.00% Flash v6.0!
    """

    def __init__(self, channels: int = 384):
        super().__init__()
        self.h_dw = nn.Conv2d(channels, channels, kernel_size=(1, 5), padding=(0, 2), groups=channels, bias=False)
        self.v_dw = nn.Conv2d(channels, channels, kernel_size=(3, 1), padding=(1, 0), groups=channels, bias=False)
        self.gn = nn.GroupNorm(16, channels)
        self.act = nn.GELU()
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.pw.weight)
        nn.init.zeros_(self.pw.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.h_dw(x) + self.v_dw(x)
        return x + self.pw(self.act(self.gn(h)))


class EncoderWithFRMZoneSVTR(EncoderWithSVTR):
    """Giữ toàn bộ trọng số EncoderWithZoneAwareSVTR của v6.0, thêm HorizontalFRM3Strip trước zone_pool."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        ch = kwargs.get("in_channels", 384)
        self.h_frm = HorizontalFRM3Strip(channels=ch)
        self.zone_pool = ZoneAwareHeightPool(channels=ch, num_zones=3)

    def pool_h_2(self, x: torch.Tensor) -> torch.Tensor:
        return self.zone_pool(self.h_frm(x))


class GTCNRTRDecoder(nn.Module):
    """
    Training-only Guided Training of CTC (GTC / PP-OCRv5 NRTR-style Lightweight Attention Decoder).
    Cắt bỏ hoàn toàn khi xuất ONNX -> 0.00 MB & 0 ms inference overhead!
    """

    def __init__(self, num_classes: int = 270, d_model: int = 256, nhead: int = 4, num_layers: int = 2, max_len: int = 128):
        super().__init__()
        # Extra tokens: BOS = num_classes, EOS = num_classes + 1, PAD = num_classes + 2
        self.bos_id = num_classes
        self.eos_id = num_classes + 1
        self.pad_id = num_classes + 2
        self.vocab_ext = num_classes + 3
        self.emb = nn.Embedding(self.vocab_ext, d_model, padding_idx=self.pad_id)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=0.1, activation="gelu", batch_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.out_proj = nn.Linear(d_model, self.vocab_ext)

    def forward(self, seq_tbd: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        # seq_tbd: [T, B, D] -> memory [B, T, D]; tgt_in: [B, L]
        mem = seq_tbd.permute(1, 0, 2).contiguous()
        B, L = tgt_in.shape
        x = self.emb(tgt_in) + self.pos[:, :L, :]
        causal_mask = torch.triu(torch.ones((L, L), device=tgt_in.device, dtype=torch.bool), diagonal=1)
        pad_mask = tgt_in.eq(self.pad_id)
        h = self.decoder(x, mem, tgt_mask=causal_mask, tgt_key_padding_mask=pad_mask)
        return self.out_proj(h)  # [B, L, vocab_ext]


class FlashRepSVTRv7(nn.Module):
    """
    Input : [B, 3, 48, W] normalized (x - 0.5) / 0.5
    Output: [T, B, num_classes] with T = W // 4
    """

    def __init__(
        self,
        num_classes: int = 270,
        in_channels: int = 3,
        use_sgm: bool = True,
        use_gtc: bool = True,
        drop_rate: float = 0.06,
        attn_drop_rate: float = 0.04,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.use_sgm = use_sgm
        self.use_gtc = use_gtc
        self.hf_stem = HighFreqStemBoost(in_channels)
        self.encoder = RepSVTREncoder(in_channels=in_channels)
        self.svtr_encoder = EncoderWithFRMZoneSVTR(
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
        self.local_conv = LocalDiacriticConv(dim=256, kernel_size=7)
        self.fc = nn.Linear(256, num_classes)
        self.sgm = SemanticGuidanceModule(256, num_classes) if use_sgm else None
        self.gtc = GTCNRTRDecoder(num_classes=num_classes, d_model=256, nhead=4, num_layers=2) if use_gtc else None

    def extract_feat_and_seq(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_hf = self.hf_stem(x)
        f2d = self.encoder(x_hf)         # [B, 384, 3, W/4]
        feat = self.svtr_encoder(f2d)    # [B, 256, 1, W/4] (HorizontalFRM3Strip -> ZoneAwareHeightPool -> SVTR)
        seq = feat.flatten(2).permute(2, 0, 1).contiguous()  # [W/4, B, 256]
        seq = self.local_conv(seq)       # [W/4, B, 256]
        return f2d, seq

    def extract_seq(self, x: torch.Tensor) -> torch.Tensor:
        _, seq = self.extract_feat_and_seq(x)
        return seq

    def forward(self, x: torch.Tensor, return_sgm: bool = False):
        seq = self.extract_seq(x)
        logits = self.fc(seq)
        if return_sgm and self.sgm is not None:
            l2r, r2l = self.sgm(seq)
            return logits, l2r, r2l
        return logits

    def load_from_v6_checkpoint(self, ckpt_path: Union[str, Path], use_ema: bool = True, verbose: bool = True) -> Dict:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        src_sd = ckpt.get("ema_state_dict") if (use_ema and "ema_state_dict" in ckpt) else ckpt.get("model_state_dict", ckpt)
        dst_sd = self.state_dict()
        loaded, new_keys = 0, []
        for k, v in dst_sd.items():
            if k in src_sd and tuple(src_sd[k].shape) == tuple(v.shape):
                dst_sd[k] = src_sd[k].clone()
                loaded += 1
            else:
                new_keys.append(k)
        self.load_state_dict(dst_sd, strict=True)
        info = {"loaded_keys": loaded, "total_keys": len(dst_sd), "new_v7_keys": len(new_keys)}
        if verbose:
            print(f"[FlashRepSVTRv7.load_from_v6_checkpoint] {info}", flush=True)
        return info

    def strip_training_heads_and_reparameterize(self) -> "FlashRepSVTRv7":
        self.eval()
        self.sgm = None
        self.gtc = None
        self.use_sgm = False
        self.use_gtc = False
        _reparameterize_module(self.encoder)
        _reparameterize_module(self.svtr_encoder)
        return self


def compute_dctc_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    in_lens: torch.Tensor,
    target_lens: torch.Tensor,
    ctc_fn: nn.CTCLoss,
    diacritic_class_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    DCTC (Self-Distillation Regularized CTC, arXiv:2308.08806):
    Tính closed-form MAP frame alignment z_t* = argmin_k (dL_CTC/dlog_p_tk / p_tk)
    rồi giám sát frame-wise Cross-Entropy (ưu tiên lớp mang dấu thanh tiếng Việt).
    0 tham số thêm, 0 MB ONNX!
    """
    log_probs = logits.log_softmax(dim=-1)
    with torch.enable_grad():
        lp_det = log_probs.detach().requires_grad_(True)
        ctc_val = ctc_fn(lp_det, targets, in_lens, target_lens)
        if not torch.isfinite(ctc_val):
            return logits.new_tensor(0.0)
        grad_lp = torch.autograd.grad(ctc_val, lp_det, retain_graph=False, create_graph=False)[0]
    with torch.no_grad():
        probs = lp_det.exp().clamp(min=1e-6)
        score = grad_lp / probs  # [T, B, C]; smaller = stronger MAP alignment
        z_star = score.argmin(dim=-1)  # [T, B]
        T, B = z_star.shape
        t_idx = torch.arange(T, device=logits.device).unsqueeze(1)
        valid_mask = t_idx < in_lens.unsqueeze(0)
        # Chỉ giám sát các frame non-blank (ký tự thật & dấu thanh) + 20% blank để chống sụp blank
        non_blank = z_star.ne(0)
        keep_mask = valid_mask & (non_blank | (torch.rand_like(probs[:, :, 0]) < 0.20))

    if not keep_mask.any():
        return logits.new_tensor(0.0)
    ce = F.cross_entropy(
        logits[keep_mask],
        z_star[keep_mask],
        weight=diacritic_class_weights,
        reduction="mean",
    )
    return ce


def build_optimizer_v7(model: FlashRepSVTRv7, lr: float = 2.5e-5, weight_decay: float = 1e-4, new_lr_mult: float = 6.0):
    enc_p, svtr_p, new_p, gtc_p, head_p = [], [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "hf_stem" in n or "h_frm" in n:
            new_p.append(p)
        elif n.startswith("gtc."):
            gtc_p.append(p)
        elif n.startswith("encoder."):
            enc_p.append(p)
        elif n.startswith("svtr_encoder.") or n.startswith("local_conv."):
            svtr_p.append(p)
        else:
            head_p.append(p)
    groups = [
        {"params": enc_p, "lr": lr * 0.18, "weight_decay": weight_decay, "name": "encoder"},
        {"params": svtr_p, "lr": lr * 0.50, "weight_decay": weight_decay, "name": "svtr_encoder"},
        {"params": new_p, "lr": lr * new_lr_mult, "weight_decay": weight_decay, "name": "v7_new"},
        {"params": gtc_p, "lr": lr * 10.0, "weight_decay": weight_decay, "name": "gtc"},
        {"params": head_p, "lr": lr, "weight_decay": weight_decay, "name": "head"},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]])
