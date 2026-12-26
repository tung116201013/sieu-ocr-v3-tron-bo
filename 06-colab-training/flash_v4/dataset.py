#!/usr/bin/env python3
"""
Dataset & Augmentation cho Flash v4.1 (RepSVTR-CTC, H=48px, RGB [-1, 1]).
Hỗ trợ trộn nhiều manifest JSONL (toan11, viethtr, synth) với trọng số tùy chỉnh
và dynamic width padding theo batch để tối ưu tốc độ trên CPU.
"""

import json
import math
import random
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class Vocab:
    def __init__(self, vocab_path: Path):
        lines = Path(vocab_path).read_text(encoding="utf-8").splitlines()
        self.tokens = [l for l in lines if len(l) > 0]
        assert self.tokens[0] == "<blank>", "First token in flash_vocab.txt must be <blank>"
        self.char2idx = {ch: i for i, ch in enumerate(self.tokens)}
        self.idx2char = {i: ch for i, ch in enumerate(self.tokens)}

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> List[int]:
        text = unicodedata.normalize("NFC", text)
        ids = []
        for ch in text:
            idx = self.char2idx.get(ch)
            if idx is not None and idx != 0:
                ids.append(idx)
        return ids

    def decode_ctc_greedy(self, indices: Sequence[int]) -> str:
        out = []
        prev = 0
        for idx in indices:
            idx = int(idx)
            if idx != 0 and idx != prev:
                ch = self.idx2char.get(idx, "")
                if ch and ch != "<blank>":
                    out.append(ch)
            prev = idx
        return "".join(out)


def augment_line_image(img_rgb: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Fast CPU document/handwriting augmentations."""
    if strength <= 0.0:
        return img_rgb

    img = img_rgb
    h, w = img.shape[:2]

    # 1. Subtle rotation / shear (±2 deg)
    if random.random() < 0.35 * strength and w >= 24 and h >= 16:
        angle = random.uniform(-2.0, 2.0) * strength
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        img = cv2.warpAffine(
            img,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

    # 2. Slight horizontal stretch (0.92 - 1.08)
    if random.random() < 0.35 * strength:
        sx = random.uniform(0.92, 1.08)
        nw = max(16, int(round(w * sx)))
        img = cv2.resize(img, (nw, h), interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]

    # 3. Brightness & contrast jitter
    if random.random() < 0.55 * strength:
        alpha = random.uniform(0.82, 1.18)
        beta = random.uniform(-18, 18)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 4. Slight Gaussian blur or downsample-upsample (defocus / low-res camera)
    r = random.random()
    if r < 0.20 * strength:
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=random.uniform(0.4, 0.9))
    elif r < 0.32 * strength and h >= 24:
        scale = random.uniform(0.65, 0.85)
        small = cv2.resize(img, (max(8, int(w * scale)), max(12, int(h * scale))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # 5. Subtle Gaussian noise
    if random.random() < 0.25 * strength:
        sigma = random.uniform(2.0, 7.0)
        noise = np.random.normal(0.0, sigma, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 6. JPEG compression artifact
    if random.random() < 0.20 * strength:
        q = random.randint(45, 85)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                img = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    return img


def resize_and_normalize_rgb(
    img_rgb: np.ndarray,
    img_h: int = 48,
    max_w: int = 512,
    pad_multiple: int = 8,
) -> np.ndarray:
    """Resize preserving aspect ratio to height=img_h, right-pad white, normalize to [-1, 1]."""
    h, w = img_rgb.shape[:2]
    raw_w = max(16, int(round(img_h * w / max(1, h))))
    draw_w = min(max_w, raw_w)
    pw = max(32, int(math.ceil(draw_w / pad_multiple) * pad_multiple))
    pw = min(max_w, pw)
    draw_w = min(draw_w, pw)

    interp = cv2.INTER_AREA if h > img_h else cv2.INTER_LINEAR
    resized = cv2.resize(img_rgb, (draw_w, img_h), interpolation=interp)

    canvas = np.full((img_h, pw, 3), 255, dtype=np.uint8)
    canvas[:, :draw_w] = resized

    arr = (canvas.astype(np.float32) / 255.0 - 0.5) / 0.5  # [-1, 1], white = +1.0
    return np.transpose(arr, (2, 0, 1))  # (3, H, W)


class FlashLineDataset(Dataset):
    def __init__(
        self,
        manifests: Sequence[Tuple[Path, float]],
        vocab: Vocab,
        img_h: int = 48,
        max_w: int = 512,
        augment: bool = False,
        aug_strength: float = 1.0,
        max_text_len: int = 96,
        seed: int = 42,
    ):
        """
        manifests: list of (jsonl_path, repeat_weight).
        If repeat_weight >= 1.0, samples are repeated (integer part + random fractional part).
        If 0 < repeat_weight < 1.0, a random subset of that fraction is taken.
        """
        self.vocab = vocab
        self.img_h = img_h
        self.max_w = max_w
        self.augment = augment
        self.aug_strength = aug_strength
        self.samples: List[Dict] = []

        rng = random.Random(seed)
        for mpath, weight in manifests:
            mpath = Path(mpath)
            if not mpath.exists() or weight <= 0:
                continue
            rows = []
            with mpath.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    text = unicodedata.normalize("NFC", rec.get("text", "")).strip()
                    if not text or len(text) > max_text_len:
                        continue
                    ids = vocab.encode(text)
                    if not ids or len(ids) != len(text):
                        continue
                    rec["text"] = text
                    rec["ids"] = ids
                    rows.append(rec)

            if not rows:
                continue

            full_reps = int(math.floor(weight))
            frac = weight - full_reps
            for _ in range(full_reps):
                self.samples.extend(rows)
            if frac > 1e-6:
                k = max(1, int(round(len(rows) * frac)))
                idxs = list(range(len(rows)))
                rng.shuffle(idxs)
                for i in idxs[:k]:
                    self.samples.append(rows[i])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        rec = self.samples[idx]
        img_bgr = cv2.imread(rec["image"], cv2.IMREAD_COLOR)
        if img_bgr is None:
            # Fallback white dummy strip to avoid crashing long runs
            img_rgb = np.full((self.img_h, 64, 3), 255, dtype=np.uint8)
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            if self.augment:
                img_rgb = augment_line_image(img_rgb, self.aug_strength)

        chw = resize_and_normalize_rgb(img_rgb, img_h=self.img_h, max_w=self.max_w, pad_multiple=8)
        return {
            "image": torch.from_numpy(chw),
            "target": torch.tensor(rec["ids"], dtype=torch.long),
            "text": rec["text"],
            "source": rec.get("source", "unknown"),
        }


def collate_flash_batch(batch: List[Dict]):
    """Pad images in batch to max width (multiple of 8) with +1.0 (white background)."""
    max_w = max(item["image"].shape[2] for item in batch)
    max_w = int(math.ceil(max_w / 8) * 8)
    img_h = batch[0]["image"].shape[1]
    bsz = len(batch)

    images = torch.ones((bsz, 3, img_h, max_w), dtype=torch.float32)
    valid_widths = []
    targets = []
    target_lengths = []
    texts = []
    sources = []

    for i, item in enumerate(batch):
        w = item["image"].shape[2]
        images[i, :, :, :w] = item["image"]
        valid_widths.append(w)
        targets.append(item["target"])
        target_lengths.append(len(item["target"]))
        texts.append(item["text"])
        sources.append(item["source"])

    return {
        "images": images,
        "targets": torch.cat(targets, dim=0),
        "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
        "valid_widths": torch.tensor(valid_widths, dtype=torch.long),
        "texts": texts,
        "sources": sources,
    }
