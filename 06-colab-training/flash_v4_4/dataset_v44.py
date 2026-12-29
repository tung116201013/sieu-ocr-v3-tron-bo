#!/usr/bin/env python3
"""
Dataset v4.4:
- Dùng `preprocess_line_v44` đồng bộ 1:1 với Web JS v4.4.
- Bổ sung `augment_v44_line` mô phỏng sát thực tế đầu ra tiền xử lý ảnh:
  1. Lưới ô ly / dòng kẻ vở học sinh + khử lưới (micro-gap 1px, gamma 2.4, soft-min 2x2)
  2. Nét móc trên/dưới của dòng lân cận lọt vào mép trên/dưới crop DBNet
  3. Bóng râm điện thoại / watermark xám nhạt sót lại / mờ nhẹ nén JPEG
"""

import json
import random
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

FLASH_V4_DIR = Path(__file__).resolve().parent.parent / "flash_v4"
FLASH_V43_DIR = Path(__file__).resolve().parent.parent / "flash_v4_3"
FLASH_V44_DIR = Path(__file__).resolve().parent
for p in (FLASH_V4_DIR, FLASH_V43_DIR, FLASH_V44_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dataset import Vocab, augment_line_image
from dataset_v43 import LengthBucketBatchSampler, collate_v43_batch
from preprocess_v44 import preprocess_line_v44


def _sim_grid_and_removal(img_rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Mô phỏng giấy vở ô ly + hiệu ứng sau khi chạy preprocess_page_v44 (micro-gap + gamma + soft-min)."""
    h, w = img_rgb.shape[:2]
    out = img_rgb.astype(np.float32)

    # 1. Tạo lưới ô ly mờ nghiêng nhẹ 0..1.8 độ hoặc ngang/dọc
    step = rng.randint(14, 28)
    grid_val = rng.uniform(175.0, 215.0)
    grid = np.full((h, w), 255.0, dtype=np.float32)
    y0 = rng.randint(0, step - 1)
    x0 = rng.randint(0, step - 1)
    for yy in range(y0, h, step):
        grid[yy, :] = grid_val
    if rng.random() < 0.75:  # 75% ô ly vuông, 25% kẻ ngang
        for xx in range(x0, w, step):
            grid[:, xx] = grid_val

    if rng.random() < 0.5:
        ang = rng.uniform(-1.8, 1.8)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        grid = cv2.warpAffine(grid, M, (w, h), borderValue=255.0)

    # Hòa lưới vào ảnh (multiply) + làm mực bút bi nhạt hơn một chút
    if rng.random() < 0.65:
        ink_fade = rng.uniform(0.55, 0.85)
        out = 255.0 - (255.0 - out) * ink_fade
    out = out * (grid[:, :, None] / 255.0)

    # 2. Mô phỏng đầu ra sau khi bộ khử ô ly chia nền (tạo vết nhạt 1px tại giao điểm lưới + gamma 2.2-2.6)
    out = np.clip(out * (255.0 / np.maximum(grid[:, :, None], 165.0)), 0, 255)
    gamma = rng.uniform(1.8, 2.5)
    out = 255.0 * np.power(out / 255.0, gamma)
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    if rng.random() < 0.55:
        er = cv2.erode(out_u8, np.ones((2, 2), np.uint8))
        alpha = rng.uniform(0.25, 0.50)
        out_u8 = np.clip(out_u8.astype(np.float32) * (1.0 - alpha) + er.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    return out_u8


def _sim_neighbor_bleed(img_rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Mô phỏng nét móc trên/dưới của dòng lân cận lọt vào 3-5px mép trên hoặc dưới khung DBNet."""
    h, w = img_rgb.shape[:2]
    if h < 20 or w < 30:
        return img_rgb
    out = img_rgb.copy()
    n_marks = rng.randint(2, 6)
    for _ in range(n_marks):
        cx = rng.randint(4, max(5, w - 5))
        top = rng.random() < 0.5
        cy = rng.randint(0, 2) if top else rng.randint(h - 3, h - 1)
        rx = rng.randint(2, 6)
        ry = rng.randint(1, 3)
        col = rng.randint(70, 165)
        cv2.ellipse(out, (cx, cy), (rx, ry), rng.uniform(-25, 25), 0, 180 if top else -180, (col, col, col), 1)
    return out


def augment_v44_line(img_rgb: np.ndarray, strength: float = 0.55) -> np.ndarray:
    rng = random
    out = img_rgb
    if rng.random() < 0.32 * strength:
        out = _sim_grid_and_removal(out, rng)
    if rng.random() < 0.25 * strength:
        out = _sim_neighbor_bleed(out, rng)
    if rng.random() < 0.55 * strength:
        out = augment_line_image(out, strength=strength * 0.85)
    return out


class FlashLineDatasetV44(Dataset):
    def __init__(
        self,
        manifests: Sequence[Tuple[Path, float]],
        vocab: Vocab,
        img_h: int = 48,
        max_w: int = 896,
        augment: bool = False,
        aug_strength: float = 0.55,
        max_text_len: int = 96,
        seed: int = 44,
    ):
        self.vocab = vocab
        self.img_h = img_h
        self.max_w = max_w
        self.augment = augment
        self.aug_strength = aug_strength
        self.samples: List[Tuple[str, str, str, int]] = []

        rng = random.Random(seed)
        for path, weight in manifests:
            rows = []
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    text = unicodedata.normalize("NFC", item["text"]).strip()
                    if not text or len(text) > max_text_len:
                        continue
                    w_est = int(item.get("w", 256))
                    h_est = max(1, int(item.get("h", 48)))
                    est_draw_w = min(max_w, max(16, int(round(img_h * w_est / h_est))))
                    rows.append((item["image"], text, item.get("source", path.stem), est_draw_w))

            if not rows:
                continue
            full_repeats = int(weight)
            frac = weight - full_repeats
            for _ in range(full_repeats):
                self.samples.extend(rows)
            if frac > 0:
                k = max(1, int(round(len(rows) * frac)))
                self.samples.extend(rng.sample(rows, min(k, len(rows))))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        img_path, text, source, _ = self.samples[idx]
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            rgb = np.full((self.img_h, 64, 3), 255, dtype=np.uint8)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if self.augment:
                rgb = augment_v44_line(rgb, self.aug_strength)

        chw = preprocess_line_v44(rgb, img_h=self.img_h, max_w=self.max_w, pad_multiple=4, enhance_thin_strokes=True)
        target = self.vocab.encode(text)
        if not target:
            target = [1]
        return {
            "image": torch.from_numpy(chw),
            "width": chw.shape[2],
            "target": torch.tensor(target, dtype=torch.long),
            "target_len": len(target),
            "text": text,
            "source": source,
        }
