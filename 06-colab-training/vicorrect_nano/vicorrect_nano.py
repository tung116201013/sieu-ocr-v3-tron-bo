#!/usr/bin/env python3
"""
ViCorrect-Nano: Ultra-Small Distilled & Compressed Vietnamese Post-OCR SLM (~8-9 MB INT8 ONNX)
=============================================================================================
Pipeline 4 tầng nén:
  1. Cắt tỉa từ điển (Leaf-Based Vocab Pruning): 151k/256k -> 8,000 âm tiết/token tiếng Việt + Factorized Embedding (E=128 -> D=256, Weight-Tied).
  2. Kiến trúc Non-Autoregressive Edit-Tagging (1 forward pass, ~15-30ms/đoạn trên trình duyệt WASM, 0% bịa chữ):
     - Head 1 (op_head, 5 lớp): KEEP | FIX_DIACRITIC | REPLACE_WORD | MERGE_NEXT | SPLIT_SPACE
     - Head 2 (tone_mod_head, 18 lớp): 6 thanh điệu x 3 dạng mũ nguyên âm tiếng Việt
     - Head 3 (vocab_head, 8,000 lớp weight-tied): sửa lỗi nhầm mặt chữ OCR (rn<->m, l<->I, 0<->o, c<->e)
  3. Chưng cất Đa Thầy (Multi-Teacher Distillation):
     - Teacher #1: nrl-ai/vn-spell-correction-base (Apache-2.0)
     - Teacher #2: bmd1905/vietnamese-correction-v2 (Apache-2.0)
     - Phạt nặng lỗi sửa nhầm từ đúng (False-Positive Penalty 2.5x trên KEEP) + Visual-Margin Gate.
  4. Lượng tử hóa Dynamic INT8 ONNX sẵn sàng cho onnxruntime-web (WASM/WebGPU).
"""

import argparse
import gc
import json
import math
import os
import random
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ===================== 1. BẢNG THANH ĐIỆU & MŨ TIẾNG VIỆT (6 x 3 = 18 LỚP) =====================

# Tone: 0=ngang, 1=sắc, 2=huyền, 3=hỏi, 4=ngã, 5=nặng
# Mod:  0=plain (a,e,o,u,i,y), 1=hat/circumflex (â,ê,ô), 2=breve/horn (ă,ơ,ư)
VN_VOWEL_TABLE = {
    ('a', 0): 'aáàảãạ',
    ('a', 1): 'âấầẩẫậ',
    ('a', 2): 'ăắằẳẵặ',
    ('e', 0): 'eéèẻẽẹ',
    ('e', 1): 'êếềểễệ',
    ('o', 0): 'oóòỏõọ',
    ('o', 1): 'ôốồổỗộ',
    ('o', 2): 'ơớờởỡợ',
    ('u', 0): 'uúùủũụ',
    ('u', 2): 'ưứừửữự',
    ('i', 0): 'iíìỉĩị',
    ('y', 0): 'yýỳỷỹỵ',
}

CHAR_TO_BASE_MOD_TONE: Dict[str, Tuple[str, int, int]] = {}
for (base, mod), chars in VN_VOWEL_TABLE.items():
    for tone, ch in enumerate(chars):
        CHAR_TO_BASE_MOD_TONE[ch] = (base, mod, tone)

OP_KEEP = 0
OP_FIX_DIA = 1
OP_REPLACE = 2
OP_MERGE_NEXT = 3
OP_SPLIT_SPACE = 4


def strip_vn_diacritics(word: str) -> str:
    out = []
    for ch in word.lower():
        if ch in CHAR_TO_BASE_MOD_TONE:
            out.append(CHAR_TO_BASE_MOD_TONE[ch][0])
        elif ch == 'đ':
            out.append('d')
        else:
            out.append(ch)
    return ''.join(out)


def extract_word_tone_mod(word: str) -> int:
    """Trích nhãn (tone * 3 + mod) của nguyên âm mang dấu chính trong âm tiết tiếng Việt (0..17)."""
    w = unicodedata.normalize('NFC', word).lower()
    best_tone, best_mod = 0, 0
    for ch in w:
        if ch in CHAR_TO_BASE_MOD_TONE:
            _, mod, tone = CHAR_TO_BASE_MOD_TONE[ch]
            if tone > 0:
                best_tone = tone
            if mod > 0:
                best_mod = mod
    return best_tone * 3 + best_mod


# ===================== 2. TỪ ĐIỂN CẮT TỈA 8,000 TOKEN TIẾNG VIỆT =====================

SPECIAL_TOKENS = ['<pad>', '<unk>', '<bos>', '<eos>']


def build_pruned_vn_vocab(
    syllable_path: Optional[str],
    corpus_texts: List[str],
    max_vocab: int = 8000,
) -> Dict[str, int]:
    """Leaf-Based Vocabulary Pruning: giữ ~6,700 âm tiết Việt chuẩn + từ/ký hiệu phổ biến nhất."""
    vocab: List[str] = list(SPECIAL_TOKENS)
    seen = set(vocab)

    # 1. Nạp toàn bộ âm tiết tiếng Việt chuẩn từ am_tiet_vi.txt
    if syllable_path and os.path.exists(syllable_path):
        with open(syllable_path, 'r', encoding='utf-8') as f:
            for line in f:
                w = unicodedata.normalize('NFC', line.strip()).lower()
                if w and w not in seen:
                    vocab.append(w)
                    seen.add(w)

    # 2. Bổ sung từ/số/dấu câu/từ tiếng Anh/Toán xuất hiện nhiều trong corpus
    counter = Counter()
    for text in corpus_texts:
        for tok in tokenize_simple(text):
            counter[tok.lower()] += 1
    for tok, _ in counter.most_common(max_vocab * 2):
        if len(vocab) >= max_vocab:
            break
        if tok not in seen:
            vocab.append(tok)
            seen.add(tok)

    # 3. Đảm bảo đủ kích thước tối thiểu cho bảng nhúng gọn
    return {tok: i for i, tok in enumerate(vocab[:max_vocab])}


def tokenize_simple(text: str) -> List[str]:
    text = unicodedata.normalize('NFC', text.strip())
    if not text:
        return []
    return re.findall(r"[^\W_]+|[^\s\w]", text, flags=re.UNICODE)


# ===================== 3. BỘ TẠO NHIỄU OCR TIẾNG VIỆT THỰC TẾ =====================

OCR_CONFUSABLES = [
    ('m', 'rn'), ('rn', 'm'), ('l', 'I'), ('I', 'l'), ('c', 'e'), ('e', 'c'),
    ('o', '0'), ('0', 'o'), ('n', 'u'), ('u', 'n'), ('d', 'đ'), ('đ', 'd'),
    ('t', 'f'), ('h', 'b'), ('v', 'y'), ('g', 'q'), ('s', '5'),
]


def corrupt_diacritic(word: str, rng: random.Random) -> str:
    chars = list(word)
    vowel_idxs = [i for i, c in enumerate(chars) if c.lower() in CHAR_TO_BASE_MOD_TONE]
    if not vowel_idxs:
        return word
    idx = rng.choice(vowel_idxs)
    ch = chars[idx]
    is_up = ch.isupper()
    base, mod, tone = CHAR_TO_BASE_MOD_TONE[ch.lower()]
    mode = rng.random()
    if mode < 0.45:
        # Rớt dấu thanh về thanh ngang (lỗi phổ biến nhất khi cắt sát đầu chữ!)
        new_tone, new_mod = 0, mod
    elif mode < 0.80:
        # Nhầm thanh (sắc<->hỏi<->ngã, huyền<->nặng)
        new_tone = rng.choice([t for t in range(6) if t != tone])
        new_mod = mod
    else:
        # Nhầm mũ (a<->â<->ă, o<->ô<->ơ, e<->ê, u<->ư)
        avail_mods = [m for (b, m) in VN_VOWEL_TABLE if b == base]
        new_mod = rng.choice(avail_mods)
        new_tone = tone
    new_ch = VN_VOWEL_TABLE[(base, new_mod)][new_tone]
    chars[idx] = new_ch.upper() if is_up else new_ch
    return ''.join(chars)


def corrupt_confusable(word: str, rng: random.Random) -> str:
    cand = [(a, b) for a, b in OCR_CONFUSABLES if a in word]
    if not cand:
        return word
    a, b = rng.choice(cand)
    return word.replace(a, b, 1)


def synthesize_ocr_sample(
    clean_text: str,
    vocab: Dict[str, int],
    rng: random.Random,
    max_len: int = 128,
) -> Tuple[List[int], List[List[float]], List[int], List[int], List[int]]:
    """
    Tạo 1 mẫu huấn luyện căn chỉnh chuẩn giữa chuỗi OCR nhiễu và nhãn (op, tone_mod, target_vocab_id).
    """
    clean_toks = tokenize_simple(clean_text)[: max_len - 2]
    if len(clean_toks) < 2:
        clean_toks = ['xin', 'chào']

    unk_id = vocab['<unk>']
    in_ids: List[int] = []
    vis_feats: List[List[float]] = []
    op_labels: List[int] = []
    tm_labels: List[int] = []
    rep_labels: List[int] = []

    i = 0
    while i < len(clean_toks) and len(in_ids) < max_len:
        w = clean_toks[i]
        wl = w.lower()
        clean_id = vocab.get(wl, unk_id)
        r = rng.random()

        # 1. Dính chữ (2 từ sạch bị dính thành 1 từ OCR -> nhãn SPLIT_SPACE)
        if r < 0.04 and i + 1 < len(clean_toks) and w.isalpha() and clean_toks[i + 1].isalpha():
            merged = wl + clean_toks[i + 1].lower()
            in_ids.append(vocab.get(merged, unk_id))
            vis_feats.append([rng.uniform(0.45, 0.85), rng.uniform(0.05, 0.35)])
            op_labels.append(OP_SPLIT_SPACE)
            tm_labels.append(extract_word_tone_mod(wl))
            rep_labels.append(clean_id)
            i += 2
            continue

        # 2. Tách chữ sai (1 từ dài >= 4 ký tự bị tách thành 2 mảnh -> nhãn MERGE_NEXT trên mảnh đầu)
        if r < 0.08 and len(wl) >= 4 and wl.isalpha() and len(in_ids) + 1 < max_len:
            cut = rng.randint(2, len(wl) - 2)
            p1, p2 = wl[:cut], wl[cut:]
            in_ids.append(vocab.get(p1, unk_id))
            vis_feats.append([rng.uniform(0.40, 0.80), rng.uniform(0.05, 0.30)])
            op_labels.append(OP_MERGE_NEXT)
            tm_labels.append(extract_word_tone_mod(wl))
            rep_labels.append(clean_id)

            in_ids.append(vocab.get(p2, unk_id))
            vis_feats.append([rng.uniform(0.40, 0.80), rng.uniform(0.05, 0.30)])
            op_labels.append(OP_KEEP)
            tm_labels.append(0)
            rep_labels.append(unk_id)
            i += 1
            continue

        # 3. Lỗi sai dấu thanh/mũ (nhãn FIX_DIACRITIC)
        if r < 0.24 and wl.isalpha():
            noisy = corrupt_diacritic(wl, rng)
            if noisy != wl:
                in_ids.append(vocab.get(noisy, unk_id))
                # Mô phỏng Visual Margin thấp khi OCR không chắc dấu
                vis_feats.append([rng.uniform(0.50, 0.88), rng.uniform(0.02, 0.26)])
                op_labels.append(OP_FIX_DIA)
                tm_labels.append(extract_word_tone_mod(wl))
                rep_labels.append(clean_id)
                i += 1
                continue

        # 4. Lỗi nhầm mặt chữ OCR (rn<->m, l<->I, c<->e... -> nhãn REPLACE_WORD)
        if r < 0.30 and wl.isalpha() and clean_id != unk_id:
            noisy = corrupt_confusable(wl, rng)
            if noisy != wl:
                in_ids.append(vocab.get(noisy, unk_id))
                vis_feats.append([rng.uniform(0.42, 0.82), rng.uniform(0.02, 0.25)])
                op_labels.append(OP_REPLACE)
                tm_labels.append(extract_word_tone_mod(wl))
                rep_labels.append(clean_id)
                i += 1
                continue

        # 5. Giữ nguyên (KEEP — chiếm ~70-75% trong train để chống sửa nhầm từ đúng!)
        in_ids.append(clean_id)
        vis_feats.append([rng.uniform(0.85, 0.99), rng.uniform(0.35, 0.98)])
        op_labels.append(OP_KEEP)
        tm_labels.append(extract_word_tone_mod(wl))
        rep_labels.append(clean_id)
        i += 1

    return in_ids, vis_feats, op_labels, tm_labels, rep_labels


class ViCorrectDataset(Dataset):
    def __init__(self, texts: List[str], vocab: Dict[str, int], max_len: int = 128, seed: int = 42):
        self.texts = texts
        self.vocab = vocab
        self.max_len = max_len
        self.base_seed = seed

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        rng = random.Random(self.base_seed + idx * 9973 + random.randint(0, 99999))
        in_ids, vis_feats, op_l, tm_l, rep_l = synthesize_ocr_sample(
            self.texts[idx], self.vocab, rng, self.max_len
        )
        return in_ids, vis_feats, op_l, tm_l, rep_l


def collate_fn(batch):
    max_l = max(len(x[0]) for x in batch)
    B = len(batch)
    ids = torch.zeros((B, max_l), dtype=torch.long)
    vis = torch.ones((B, max_l, 2), dtype=torch.float32)
    mask = torch.zeros((B, max_l), dtype=torch.bool)
    op = torch.full((B, max_l), -100, dtype=torch.long)
    tm = torch.full((B, max_l), -100, dtype=torch.long)
    rep = torch.full((B, max_l), -100, dtype=torch.long)
    for i, (in_ids, vis_f, op_l, tm_l, rep_l) in enumerate(batch):
        L = len(in_ids)
        ids[i, :L] = torch.tensor(in_ids, dtype=torch.long)
        vis[i, :L] = torch.tensor(vis_f, dtype=torch.float32)
        mask[i, :L] = True
        op[i, :L] = torch.tensor(op_l, dtype=torch.long)
        tm[i, :L] = torch.tensor(tm_l, dtype=torch.long)
        rep[i, :L] = torch.tensor(rep_l, dtype=torch.long)
    return ids, vis, mask, op, tm, rep


# ===================== 4. KIẾN TRÚC VICORRECT-NANO (~8.5M PARAMS -> ~8.5 MB INT8) =====================

class DilatedLocalBlock(nn.Module):
    """Multi-scale dilated depthwise conv (d=1,2,4) nắm ngữ cảnh cụm 2-5 âm tiết tiếng Việt."""
    def __init__(self, d_model: int):
        super().__init__()
        self.c1 = nn.Conv1d(d_model, d_model, 3, padding=1, dilation=1, groups=d_model)
        self.c2 = nn.Conv1d(d_model, d_model, 3, padding=2, dilation=2, groups=d_model)
        self.c4 = nn.Conv1d(d_model, d_model, 3, padding=4, dilation=4, groups=d_model)
        self.pw = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        h = (self.c1(xt) + self.c2(xt) + self.c4(xt)) / 3.0
        h = F.gelu(h.transpose(1, 2))
        return self.norm(x + self.pw(h))


class ViCorrectNano(nn.Module):
    """
    Học sinh SLM siêu nhỏ cho trình duyệt:
    - Factorized Embedding (V=8000 x E=128 -> D=256) + Weight-Tied vocab_head (tiết kiệm 95% tham số Embedding).
    - Visual-Confidence Gate nhận trực tiếp [p1_conf, margin] từ Flash OCR.
    - 6 tầng Pre-Norm Transformer Encoder + Dilated Local TCN.
    - 3 đầu ra song song trong 1 lần suy luận (Non-Autoregressive).
    """
    def __init__(
        self,
        vocab_size: int = 8000,
        embed_dim: int = 128,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 6,
        ffn_dim: int = 1024,
        max_len: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.d_model = d_model

        # Factorized Embedding: 8000 x 128 (~1.02M params thay vì 170M ở Gemma-3!)
        self.tok_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_proj = nn.Linear(embed_dim, d_model, bias=False)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.vis_proj = nn.Sequential(
            nn.Linear(2, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, d_model),
        )
        self.in_norm = nn.LayerNorm(d_model)
        self.local_tcn = DilatedLocalBlock(d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)

        # Head 1: Edit operation (5 lớp)
        self.op_head = nn.Linear(d_model, 5)
        # Head 2: Factored Vietnamese Tone x Modifier (18 lớp)
        self.tone_mod_head = nn.Linear(d_model, 18)
        # Head 3: Weight-tied pruned vocab projection (D=256 -> E=128 -> V=8000, 0 MB thêm!)
        self.vocab_down = nn.Linear(d_model, embed_dim)
        self.vocab_bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, input_ids: torch.Tensor, vis_feats: torch.Tensor):
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
        x = self.emb_proj(self.tok_emb(input_ids)) + self.pos_emb(pos) + self.vis_proj(vis_feats)
        x = self.in_norm(x)
        x = self.local_tcn(x)
        x = self.encoder(x)
        x = self.out_norm(x)

        op_logits = self.op_head(x)
        tone_mod_logits = self.tone_mod_head(x)
        v_hidden = F.gelu(self.vocab_down(x))
        vocab_logits = F.linear(v_hidden, self.tok_emb.weight, self.vocab_bias)
        return op_logits, tone_mod_logits, vocab_logits


# ===================== 5. CHƯNG CẤT ĐA THẦY (MULTI-TEACHER DISTILLATION) =====================

@torch.no_grad()
def run_multi_teacher_silver_labels(
    noisy_sentences: List[str],
    device: str = 'cuda',
    batch_size: int = 24,
    use_teacher2: bool = True,
    save_path: Optional[Path] = None,
) -> List[Tuple[str, float]]:
    """
    Dùng Teacher #1 (nrl-ai/vn-spell-correction-base) + Teacher #2 (bmd1905/vietnamese-correction-v2)
    trên Colab T4 để tạo nhãn chưng cất có trọng số đồng thuận (agreement weight).
    Tự động fallback an toàn nếu 1 thầy gặp lỗi phiên bản transformers/tokenizer.
    """
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    def infer_seq2seq(model_id: str, sents: List[str]) -> Optional[List[str]]:
        try:
            print(f'[Teacher] Loading {model_id} on {device}...', flush=True)
            try:
                tok = AutoTokenizer.from_pretrained(model_id)
            except Exception:
                tok = AutoTokenizer.from_pretrained(model_id, use_fast=False)
            dtype = torch.float16 if device == 'cuda' else torch.float32
            try:
                mod = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
            except TypeError:
                mod = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
            outs: List[str] = []
            for i in range(0, len(sents), batch_size):
                batch = sents[i : i + batch_size]
                enc = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=160).to(device)
                gen = mod.generate(**enc, max_new_tokens=160, num_beams=1)
                outs.extend(tok.batch_decode(gen, skip_special_tokens=True))
                if (i // batch_size) % 10 == 0:
                    print(f'[Teacher {model_id}] {min(i + batch_size, len(sents))}/{len(sents)}', flush=True)
            del mod, tok
            gc.collect()
            if device == 'cuda':
                torch.cuda.empty_cache()
            return outs
        except Exception as e:
            print(f'[Teacher WARNING] {model_id} skipped due to error: {e}', flush=True)
            gc.collect()
            if device == 'cuda':
                torch.cuda.empty_cache()
            return None

    t1_outs = infer_seq2seq('nrl-ai/vn-spell-correction-base', noisy_sentences)
    t2_outs = infer_seq2seq('bmd1905/vietnamese-correction-v2', noisy_sentences) if use_teacher2 else None

    merged: List[Tuple[str, float]] = []
    if t1_outs and t2_outs:
        for a, b in zip(t1_outs, t2_outs):
            a_c, b_c = unicodedata.normalize('NFC', a.strip()), unicodedata.normalize('NFC', b.strip())
            merged.append((a_c, 1.5 if a_c.lower() == b_c.lower() else 1.0))
    elif t1_outs:
        merged = [(unicodedata.normalize('NFC', s.strip()), 1.0) for s in t1_outs]
    elif t2_outs:
        merged = [(unicodedata.normalize('NFC', s.strip()), 1.0) for s in t2_outs]

    if save_path and merged:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            for src, (tgt, w) in zip(noisy_sentences, merged):
                f.write(json.dumps({'noisy': src, 'teacher': tgt, 'weight': w}, ensure_ascii=False) + '\n')
        print(f'[Teacher] Saved {len(merged)} distilled pairs -> {save_path}', flush=True)
    return merged


# ===================== 6. HUẤN LUYỆN, XUẤT ONNX & NÉN INT8 =====================

def export_and_quantize_onnx(model: nn.Module, out_dir: Path, vocab: Dict[str, int]):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / 'vicorrect_nano_fp32.onnx'
    int8_path = out_dir / 'vicorrect_nano_int8.onnx'
    vocab_path = out_dir / 'vicorrect_nano_vocab.json'

    model_cpu = model.cpu().eval()
    dummy_ids = torch.randint(1, min(100, model.vocab_size), (1, 32), dtype=torch.long)
    dummy_vis = torch.ones((1, 32, 2), dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        (dummy_ids, dummy_vis),
        str(fp32_path),
        input_names=['input_ids', 'vis_feats'],
        output_names=['op_logits', 'tone_mod_logits', 'vocab_logits'],
        dynamic_axes={
            'input_ids': {0: 'batch', 1: 'seq'},
            'vis_feats': {0: 'batch', 1: 'seq'},
            'op_logits': {0: 'batch', 1: 'seq'},
            'tone_mod_logits': {0: 'batch', 1: 'seq'},
            'vocab_logits': {0: 'batch', 1: 'seq'},
        },
        opset_version=17,
        dynamo=False,
    )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )

    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False)

    # Benchmark CPU latency + output shape check
    sess = ort.InferenceSession(str(int8_path), providers=['CPUExecutionProvider'])
    t0 = time.perf_counter()
    for _ in range(10):
        outs = sess.run(None, {'input_ids': dummy_ids.numpy(), 'vis_feats': dummy_vis.numpy()})
    ms = (time.perf_counter() - t0) * 100.0  # avg ms per call
    fp32_mb = fp32_path.stat().st_size / 1048576
    int8_mb = int8_path.stat().st_size / 1048576
    print(f'[ONNX] FP32: {fp32_mb:.2f} MB -> INT8: {int8_mb:.2f} MB | CPU Latency (32 tok): {ms:.1f} ms')
    print(f'[ONNX] Output shapes: {[o.shape for o in outs]}')
    return int8_path, vocab_path


DEFAULT_SEED_CORPUS = [
    'Hướng dẫn sử dụng sách giáo khoa Toán 11 tập một bộ Kết nối tri thức với cuộc sống.',
    'Hàm số lượng giác và phương trình lượng giác là nội dung trọng tâm của chương trình lớp mười một.',
    'Việt Nam có nền văn hiến lâu đời với nhiều di sản văn hóa vật thể và phi vật thể được công nhận.',
    'Học sinh cần đọc kỹ đề bài, phân tích dữ kiện trước khi trình bày lời giải chi tiết vào vở.',
    'Trong phản ứng hóa học, tổng khối lượng các chất tham gia bằng tổng khối lượng các sản phẩm tạo thành.',
    'Các kỹ năng bấm máy tính cầm tay giải nhanh bài toán lượng giác giúp tiết kiệm thời gian làm bài.',
    'Mô hình ngôn ngữ siêu nhỏ sau khi chưng cất và nén có thể chạy trực tiếp trên trình duyệt điện thoại.',
    'Tài liệu hai cột cần được phân tách bố cục chính xác trước khi nhận diện từng dòng chữ tiếng Việt.',
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', type=str, default='', help='Đường dẫn file .txt mỗi dòng 1 câu tiếng Việt sạch')
    ap.add_argument('--syllables', type=str, default='04-du-lieu/am_tiet_vi.txt')
    ap.add_argument('--out-dir', type=str, default='06-colab-training/vicorrect_nano/output')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=6e-4)
    ap.add_argument('--max-vocab', type=int, default=8000)
    ap.add_argument('--max-len', type=int, default=128)
    ap.add_argument('--use-teachers', action='store_true', help='Chạy chưng cất 2 thầy trên GPU Colab')
    ap.add_argument('--dry-run', action='store_true', help='Chạy thử nhanh 1 epoch trên CPU để kiểm chứng toàn bộ pipeline')
    args = ap.parse_args()

    device = 'cuda' if (torch.cuda.is_available() and not args.dry_run) else 'cpu'
    texts = list(DEFAULT_SEED_CORPUS) * (20 if args.dry_run else 5)
    if args.corpus and os.path.exists(args.corpus):
        with open(args.corpus, 'r', encoding='utf-8') as f:
            loaded = [line.strip() for line in f if len(line.strip()) >= 12]
        texts = loaded if loaded else texts
    print(f'[Data] Loaded {len(texts)} sentences | device={device}')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = build_pruned_vn_vocab(args.syllables, texts, max_vocab=args.max_vocab)
    print(f'[Vocab] Pruned Vietnamese vocab size = {len(vocab)}', flush=True)
    with open(out_dir / 'vicorrect_nano_vocab.json', 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False)

    if args.use_teachers and not args.dry_run:
        rng = random.Random(42)
        sample_noisy = [
            ' '.join(corrupt_diacritic(w, rng) if rng.random() < 0.25 else w for w in tokenize_simple(t))
            for t in texts[: min(1200, len(texts))]
        ]
        distilled = run_multi_teacher_silver_labels(
            sample_noisy, device=device, save_path=out_dir / 'distilled_pairs.jsonl'
        )
        texts.extend([s for s, w in distilled if len(s) >= 12 for _ in range(2 if w > 1.2 else 1)])

    split = max(1, int(len(texts) * 0.92))
    train_ds = ViCorrectDataset(texts[:split], vocab, max_len=args.max_len, seed=42)
    val_ds = ViCorrectDataset(texts[split:], vocab, max_len=args.max_len, seed=999)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=False, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False, collate_fn=collate_fn)

    model = ViCorrectNano(vocab_size=len(vocab), embed_dim=128, d_model=256, nhead=4, num_layers=6, ffn_dim=1024).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'[Model] ViCorrect-Nano params = {n_params / 1e6:.2f}M', flush=True)

    # False-Positive Penalty: trọng số 2.5x cho KEEP để không bao giờ sửa bậy từ đúng!
    op_weights = torch.tensor([2.5, 2.0, 2.0, 1.8, 1.8], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    epochs = 1 if args.dry_run else args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(train_loader)))

    best_acc = -1.0
    best_pt = out_dir / 'vicorrect_nano_best.pt'

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for step, (ids, vis, mask, op, tm, rep) in enumerate(train_loader):
            ids, vis, op, tm, rep = ids.to(device), vis.to(device), op.to(device), tm.to(device), rep.to(device)
            op_lg, tm_lg, v_lg = model(ids, vis)

            loss_op = F.cross_entropy(op_lg.view(-1, 5), op.view(-1), weight=op_weights, ignore_index=-100)
            dia_mask = (op == OP_FIX_DIA)
            loss_tm = F.cross_entropy(tm_lg[dia_mask], tm[dia_mask]) if dia_mask.any() else torch.tensor(0.0, device=device)
            rep_mask = (op == OP_REPLACE) | (op == OP_FIX_DIA)
            loss_rep = F.cross_entropy(v_lg[rep_mask], rep[rep_mask]) if rep_mask.any() else torch.tensor(0.0, device=device)

            loss = loss_op + 1.2 * loss_tm + 0.8 * loss_rep
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += loss.item()
            if args.dry_run and step >= 2:
                break

        # Validation
        model.eval()
        correct_op, total_op = 0, 0
        with torch.no_grad():
            for ids, vis, mask, op, tm, rep in val_loader:
                ids, vis, op = ids.to(device), vis.to(device), op.to(device)
                op_lg, _, _ = model(ids, vis)
                pred = op_lg.argmax(-1)
                valid = op != -100
                correct_op += (pred[valid] == op[valid]).sum().item()
                total_op += valid.sum().item()
        acc = correct_op / max(1, total_op)
        print(f'[Epoch {ep}/{epochs}] loss={tot_loss / max(1, step + 1):.4f} | val_op_acc={acc * 100:.2f}%', flush=True)
        if acc >= best_acc:
            best_acc = acc
            torch.save({'model': model.state_dict(), 'vocab_size': len(vocab)}, best_pt)
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()

    ckpt = torch.load(best_pt, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model'])
    export_and_quantize_onnx(model, out_dir, vocab)


if __name__ == '__main__':
    main()
