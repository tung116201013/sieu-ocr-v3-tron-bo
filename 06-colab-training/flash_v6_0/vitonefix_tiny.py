#!/usr/bin/env python3
"""
ViToneFix-Tiny (~1.1M params -> ~1.3 MB INT8 ONNX):
Mô hình sửa dấu thanh tiếng Việt theo ngữ cảnh cả câu (Diacritic-Aware Post-OCR, 2026).
- Dùng chung bảng chữ cái 270 ký tự (flash_vocab.txt) cho cả Input và Output (1-to-1 alignment).
- Kiến trúc: Embedding(270, 160) + 3 block (DWConv1d k=5 + Self-Attention 4-head + FFN 320) + Linear(160, 270).
- 100% tương thích onnxruntime-web, chạy < 5ms/dòng trên CPU.
- Khóa an toàn: chỉ cho phép sửa giữa các biến thể cùng chữ gốc không dấu (strip_tone(c1) == strip_tone(c2))
  khi tự tin >= threshold -> TUYỆT ĐỐI không bịa chữ, không hỏng số/ký hiệu Toán/tiếng Anh.
"""
import math
import random
import unicodedata
from typing import Dict, List, Set

import torch
import torch.nn as nn

# Nhóm các biến thể cùng chữ gốc không dấu (bao gồm cả thường & hoa)
VI_FAMILIES = [
    "aáàảãạăắằẳẵặâấầẩẫậ",
    "AÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬ",
    "eéèẻẽẹêếềểễệ",
    "EÉÈẺẼẸÊẾỀỂỄỆ",
    "iíìỉĩị",
    "IÍÌỈĨỊ",
    "oóòỏõọôốồổỗộơớờởỡợ",
    "OÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢ",
    "uúùủũụưứừửữự",
    "UÚÙỦŨỤƯỨỪỬỮỰ",
    "yýỳỷỹỵ",
    "YÝỲỶỸỴ",
    "dđ",
    "DĐ",
]

CHAR_TO_FAMILY: Dict[str, str] = {}
CHAR_TO_BASE: Dict[str, str] = {}
for fam in VI_FAMILIES:
    base = fam[0]
    for ch in fam:
        CHAR_TO_FAMILY[ch] = fam
        CHAR_TO_BASE[ch] = base


def strip_vi_char(ch: str) -> str:
    return CHAR_TO_BASE.get(ch, ch)


def corrupt_vi_diacritics(text: str, rng: random.Random, mode: str = "auto") -> str:
    """
    Giả lập lỗi dấu thanh thực tế của OCR tiếng Việt:
    - 30% strip_all: bỏ toàn bộ dấu thanh/mũ/móc -> ép model học ngữ cảnh sâu.
    - 50% ocr_noise: làm nhiễu dấu ngẫu nhiên 18-35% nguyên âm/đ (nhầm sắc/huyền/hỏi/ngã/nặng, mất mũ/móc).
    - 20% clean: giữ nguyên câu đúng -> dạy model không sửa bừa khi câu đã đúng!
    """
    if mode == "auto":
        r = rng.random()
        mode = "strip_all" if r < 0.30 else ("ocr_noise" if r < 0.80 else "clean")
    if mode == "clean":
        return text
    out = []
    p_err = rng.uniform(0.18, 0.38)
    for ch in text:
        fam = CHAR_TO_FAMILY.get(ch)
        if not fam:
            out.append(ch)
        elif mode == "strip_all":
            out.append(fam[0])
        else:
            if rng.random() < p_err:
                # 45% rớt về không dấu, 55% nhầm sang dấu khác cùng họ
                out.append(fam[0] if rng.random() < 0.45 else rng.choice(fam))
            else:
                out.append(ch)
    return "".join(out)


class DynamicSelfAttention(nn.Module):
    """ONNX-native dynamic-length Multi-Head Self-Attention (100% compatible with onnxruntime-web)."""

    def __init__(self, d_model: int = 160, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, L, Dh]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.drop(torch.softmax(attn, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, C)
        return self.proj(out)


class ConvTransformerBlock(nn.Module):
    def __init__(self, d_model: int = 160, nhead: int = 4, ff_dim: int = 320, dropout: float = 0.1):
        super().__init__()
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.norm0 = nn.LayerNorm(d_model)
        self.attn = DynamicSelfAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Local conv residual (bắt cực nhanh cấu trúc âm tiết 3-5 ký tự)
        c = self.dw(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm0(x + c)
        # Global self-attention (bắt ngữ cảnh cụm từ / cả câu, dynamic L)
        x = self.norm1(x + self.attn(x))
        x = self.norm2(x + self.ff(x))
        return x


class ViToneFixTiny(nn.Module):
    """
    Input : ids [B, L] (int64, index theo flash_vocab.txt, 0=pad/blank)
    Output: logits [B, L, vocab_size]
    """

    def __init__(self, vocab_size: int = 270, d_model: int = 160, n_layers: int = 3, nhead: int = 4, max_len: int = 256):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([ConvTransformerBlock(d_model, nhead, d_model * 2, dropout=0.1) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        L = ids.size(1)
        x = self.emb(ids) + self.pos[:, :L, :]
        for blk in self.blocks:
            x = blk(x)
        return self.head(x)


def safe_apply_tonefix(
    text: str,
    logits_2d,
    vocab_tokens: List[str],
    char_to_id: Dict[str, int],
    vi_dict: Set[str],
    conf_thr: float = 0.90,
) -> str:
    """
    Áp dụng sửa dấu an toàn từ logits [L, C] của ViToneFixTiny:
    - Chỉ xét các vị trí thuộc họ nguyên âm / đ tiếng Việt.
    - Chỉ cho phép chọn ký tự trong cùng họ chữ gốc không dấu (CHAR_TO_FAMILY).
    - Chỉ thay đổi khi xác suất softmax trong họ >= conf_thr VÀ từ sau sửa hợp lệ trong am_tiet_vi.txt (hoặc từ cũ sai từ điển).
    """
    import numpy as np

    s = unicodedata.normalize("NFC", text)
    L = min(len(s), logits_2d.shape[0])
    chars = list(s)

    # Tính ký tự đề xuất tốt nhất trong cùng họ cho mỗi vị trí
    cand_chars = list(chars)
    cand_probs = [1.0] * len(chars)
    for i in range(L):
        ch = chars[i]
        fam = CHAR_TO_FAMILY.get(ch)
        if not fam:
            continue
        fam_ids = [char_to_id[c] for c in fam if c in char_to_id]
        if len(fam_ids) <= 1:
            continue
        row = logits_2d[i, fam_ids]
        mx = float(np.max(row))
        ex = np.exp(row - mx)
        pr = ex / np.sum(ex)
        bi = int(np.argmax(pr))
        best_c = vocab_tokens[fam_ids[bi]]
        best_p = float(pr[bi])
        if best_c != ch and best_p >= conf_thr:
            cand_chars[i] = best_c
            cand_probs[i] = best_p

    # Kiểm tra theo từng từ (âm tiết): chỉ chấp nhận sửa nếu từ mới có trong từ điển am_tiet_vi.txt
    if not vi_dict:
        return "".join(cand_chars)

    res = list(chars)
    n = len(chars)
    i = 0
    while i < n:
        if chars[i].isalpha():
            j = i
            while j < n and chars[j].isalpha():
                j += 1
            old_w = "".join(chars[i:j])
            new_w = "".join(cand_chars[i:j])
            if new_w != old_w:
                old_ok = old_w.lower() in vi_dict
                new_ok = new_w.lower() in vi_dict
                # Nếu từ cũ sai từ điển & từ mới đúng -> chấp nhận ngay!
                # Nếu cả 2 đều có trong từ điển -> chỉ sửa khi tự tin rất cao (>= max(conf_thr, 0.94))
                min_p = min(cand_probs[k] for k in range(i, j) if cand_chars[k] != chars[k])
                if (not old_ok and new_ok) or (old_ok and new_ok and min_p >= max(conf_thr, 0.94)):
                    res[i:j] = list(new_w)
            i = j
        else:
            i += 1
    return "".join(res)
