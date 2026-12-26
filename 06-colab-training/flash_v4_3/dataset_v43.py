#!/usr/bin/env python3
"""
Dataset v4.3:
- Auto-trim lề trắng thừa 2 đầu dòng
- Stroke Enhancement nhẹ cho ảnh viết tay nét siêu mảnh (ink% < 4.5%, vd VNOnDB)
- Length-Bucketed BatchSampler: gom các dòng cùng chiều rộng vào batch -> tăng tốc train CPU ~1.8x
"""

import json
import math
import random
import sys
import unicodedata
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

FLASH_V4_DIR = Path(__file__).resolve().parent.parent / "flash_v4"
if str(FLASH_V4_DIR) not in sys.path:
    sys.path.insert(0, str(FLASH_V4_DIR))

from dataset import Vocab, augment_line_image


def preprocess_v43_line_rgb(
    img_rgb: np.ndarray,
    img_h: int = 48,
    max_w: int = 896,
    pad_multiple: int = 4,
    enhance_thin_strokes: bool = True,
) -> np.ndarray:
    """Auto-trim horizontal margins, thicken ultra-thin strokes (ink<4.5%), resize H=48, normalize [-1, 1]."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    # 1. Auto-trim excess horizontal white margins
    ink_mask = gray < 225
    col_has_ink = ink_mask.any(axis=0)
    if col_has_ink.any():
        xs = np.where(col_has_ink)[0]
        x1 = max(0, int(xs[0]) - 6)
        x2 = min(img_rgb.shape[1], int(xs[-1]) + 7)
        if x2 - x1 >= 12:
            img_rgb = img_rgb[:, x1:x2]
            gray = gray[:, x1:x2]

    # 2. Stroke enhancement for ultra-thin handwriting (e.g., VNOnDB ink% ~ 3.7%)
    if enhance_thin_strokes:
        ink_pct = float((gray < 190).mean() * 100.0)
        if 0.3 < ink_pct < 4.8:
            kernel = np.ones((2, 2), np.uint8)
            eroded = cv2.erode(img_rgb, kernel, iterations=1)
            img_rgb = cv2.addWeighted(img_rgb, 0.35, eroded, 0.65, 0)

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

    arr = (canvas.astype(np.float32) / 255.0 - 0.5) / 0.5
    return np.transpose(arr, (2, 0, 1))


class FlashLineDatasetV43(Dataset):
    def __init__(
        self,
        manifests: Sequence[Tuple[Path, float]],
        vocab: Vocab,
        img_h: int = 48,
        max_w: int = 896,
        augment: bool = False,
        aug_strength: float = 0.6,
        max_text_len: int = 96,
        seed: int = 42,
    ):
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
                    rec["est_len"] = len(text)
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
            img_rgb = np.full((self.img_h, 64, 3), 255, dtype=np.uint8)
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            if self.augment:
                img_rgb = augment_line_image(img_rgb, self.aug_strength)

        chw = preprocess_v43_line_rgb(img_rgb, img_h=self.img_h, max_w=self.max_w, pad_multiple=4)
        return {
            "image": torch.from_numpy(chw),
            "target": torch.tensor(rec["ids"], dtype=torch.long),
            "text": rec["text"],
            "source": rec.get("source", "unknown"),
        }


class LengthBucketBatchSampler(Sampler[List[int]]):
    """Groups similar-length lines into batches to minimize wasted white-pad FLOPs on CPU."""

    def __init__(self, lengths: List[int], batch_size: int, seed: int = 42, drop_last: bool = True):
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        # Add mild jitter to length so batches vary across epochs
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i] + rng.uniform(-4, 4))
        batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if self.drop_last and batches and len(batches[-1]) < self.batch_size:
            batches.pop()
        rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def collate_v43_batch(batch: List[Dict]):
    max_w = max(item["image"].shape[2] for item in batch)
    max_w = int(math.ceil(max_w / 4) * 4)
    img_h = batch[0]["image"].shape[1]
    bsz = len(batch)

    images = torch.ones((bsz, 3, img_h, max_w), dtype=torch.float32)
    valid_widths, targets, target_lengths, texts, sources = [], [], [], [], []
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
