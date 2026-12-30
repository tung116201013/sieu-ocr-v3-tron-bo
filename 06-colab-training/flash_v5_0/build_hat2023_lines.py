#!/usr/bin/env python3
"""
Giai đoạn 1 (Flash v5.0): Xây dựng 12.000 dòng chữ viết tay tiếng Việt từ 103.000 từ thật HAT2023.
- Ghép 4..9 từ viết tay thật trên cùng 1 dòng với căn baseline tự nhiên, giãn khoảng trắng ngẫu nhiên,
  xen kẽ nền trắng sạch / dòng kẻ ngang mờ / ô ly mờ để khớp 1:1 với ảnh chụp vở thực tế sau tiền xử lý.
- Xuất sẵn 2 bảng QA (50 dòng ngẫu nhiên) để Helium QA kiểm duyệt trước khi đưa vào train.
"""
import io
import json
import random
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

REPO = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
HAT_PARQUET = Path("/home/antigravity/flash_v4_train/hf_resources/hat2023/data/train-00000-of-00001-07d2f35aebc96aa4.parquet")
OUT_DIR = Path("/home/antigravity/flash_v4_train/v50_dataset/hat2023_lines")
IMG_DIR = OUT_DIR / "images"
QA_DIR = OUT_DIR / "qa_sheets"


def decode_img_bytes(b: bytes) -> np.ndarray | None:
    arr = np.frombuffer(b, dtype=np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return im


def clean_word_crop(bgr: np.ndarray, target_h: int) -> np.ndarray | None:
    if bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    if h < 10 or w < 8:
        return None
    # Chuẩn hóa nền sáng trắng nhẹ (giữ nét mực tự nhiên)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bg = float(np.percentile(gray, 92))
    if bg < 80:
        return None
    norm = np.clip(bgr.astype(np.float32) * (250.0 / max(bg, 1.0)), 0, 255).astype(np.uint8)
    # Cắt viền trắng dư trái/phải
    g2 = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    cols = np.where((g2 < 215).any(axis=0))[0]
    if len(cols) < 4:
        return None
    x0, x1 = max(0, int(cols[0]) - 2), min(w, int(cols[-1]) + 3)
    norm = norm[:, x0:x1]
    h, w = norm.shape[:2]
    sc = target_h / float(h)
    nw = max(6, int(round(w * sc)))
    if nw > 280:
        return None
    return cv2.resize(norm, (nw, target_h), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC)


def add_subtle_paper_lines(canvas: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = canvas.shape[:2]
    mode = rng.random()
    if mode < 0.65:
        return canvas  # Nền trắng sạch giống CamScanner Pro v3
    out = canvas.copy()
    line_col = rng.randint(215, 238)
    if mode < 0.85:
        # Kẻ ngang mờ (vở kẻ ngang)
        y_base = int(h * rng.uniform(0.72, 0.84))
        cv2.line(out, (0, y_base), (w, y_base), (line_col, line_col, line_col), 1)
    else:
        # Ô ly mờ (vở ô ly)
        step = rng.randint(18, 28)
        for y in range(rng.randint(4, step), h, step):
            cv2.line(out, (0, y), (w, y), (line_col, line_col, line_col), 1)
        for x in range(rng.randint(4, step), w, step):
            cv2.line(out, (x, 0), (x, h), (line_col, line_col, line_col), 1)
    # Giữ nguyên mực đậm trên nền kẻ
    dark = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) < 190
    out[dark] = canvas[dark]
    return out


def main():
    t0 = time.time()
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    vocab_set = set((REPO / "05-models/flash_v4.8_vocab.txt").read_text(encoding="utf-8").splitlines())
    table = pq.read_table(HAT_PARQUET, columns=["image", "text"])
    n_raw = table.num_rows
    print(f"[HAT2023] Loaded {n_raw:,} rows from parquet in {time.time()-t0:.1f}s", flush=True)

    # Lọc các từ viết tay hợp lệ (nằm 100% trong vocab, 1..20 ký tự, không ký tự rác)
    valid_indices = []
    texts = table["text"].to_pylist()
    for i, raw_t in enumerate(texts):
        if not raw_t:
            continue
        t = unicodedata.normalize("NFC", str(raw_t)).strip()
        if not (1 <= len(t) <= 20) or " " in t or "*" in t:
            continue
        if all(c in vocab_set for c in t):
            valid_indices.append((i, t))

    print(f"[HAT2023] Valid clean word samples: {len(valid_indices):,} / {n_raw:,}", flush=True)
    img_col = table["image"]

    rng = random.Random(5050)
    TARGET_LINES = 12000
    rows = []

    for li in range(TARGET_LINES):
        n_words = rng.randint(4, 9)
        line_h = rng.randint(44, 62)
        picks = [rng.choice(valid_indices) for _ in range(n_words)]
        word_imgs, word_txts = [], []
        for idx_row, txt in picks:
            cell = img_col[idx_row].as_py()
            b = cell["bytes"] if isinstance(cell, dict) else cell
            im = decode_img_bytes(b)
            # Thay đổi chiều cao từng từ nhẹ ±8% cho tự nhiên
            wh = max(28, int(round(line_h * rng.uniform(0.88, 1.06))))
            wc = clean_word_crop(im, wh)
            if wc is not None:
                word_imgs.append(wc)
                word_txts.append(txt)
        if len(word_imgs) < 3:
            continue

        full_text = " ".join(word_txts)
        if len(full_text) > 84:
            continue

        pad_l, pad_r = rng.randint(6, 14), rng.randint(6, 14)
        gaps = [rng.randint(10, 22) for _ in range(len(word_imgs) - 1)]
        max_h = max(im.shape[0] for im in word_imgs) + rng.randint(6, 14)
        tot_w = pad_l + pad_r + sum(im.shape[1] for im in word_imgs) + sum(gaps)
        if tot_w > 980:
            continue

        canvas = np.full((max_h, tot_w, 3), 252, dtype=np.uint8)
        cx = pad_l
        for wi, wim in enumerate(word_imgs):
            wh, ww = wim.shape[:2]
            # Căn theo baseline dưới kèm rung nhẹ ±3px
            y0 = max(0, min(max_h - wh, (max_h - wh) // 2 + rng.randint(-3, 3)))
            canvas[y0 : y0 + wh, cx : cx + ww] = np.minimum(canvas[y0 : y0 + wh, cx : cx + ww], wim)
            cx += ww + (gaps[wi] if wi < len(gaps) else 0)

        canvas = add_subtle_paper_lines(canvas, rng)
        out_p = IMG_DIR / f"hat_l{li:05d}.jpg"
        cv2.imwrite(str(out_p), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        rows.append({
            "image": str(out_p),
            "text": full_text,
            "source": "hat2023_composed_htr",
            "w": int(tot_w),
            "h": int(max_h),
        })
        if (li + 1) % 3000 == 0:
            print(f"  Generated {len(rows):,}/{TARGET_LINES:,} lines | {time.time()-t0:.0f}s", flush=True)

    manifest_p = OUT_DIR / "train_hat2023_lines.jsonl"
    manifest_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"[HAT2023 DONE] {len(rows):,} composed handwritten lines -> {manifest_p} ({time.time()-t0:.1f}s)", flush=True)

    # Render 2 bảng QA (50 dòng) cho Helium QA kiểm duyệt
    sample = rng.sample(rows, min(50, len(rows)))
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    for si in range(0, len(sample), 25):
        chunk = sample[si : si + 25]
        W, ROW_H = 1480, 76
        cv_im = Image.new("RGB", (W, len(chunk) * ROW_H + 34), (255, 255, 255))
        dr = ImageDraw.Draw(cv_im)
        dr.text((12, 8), f"HAT2023 COMPOSED HANDWRITING QA SHEET {si//25 + 1} ({len(chunk)} lines)", fill=(0, 0, 140), font=font)
        for idx, r in enumerate(chunk):
            y = 34 + idx * ROW_H
            dr.line([(0, y), (W, y)], fill=(210, 210, 210), width=1)
            im = Image.open(r["image"]).convert("RGB")
            sc = min(50.0 / im.height, 700.0 / im.width, 1.0)
            im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)
            cv_im.paste(im, (10, y + 10))
            dr.text((725, y + 22), f"#{si+idx+1:02d} {r['text']}", fill=(0, 100, 0), font=font)
        out_q = QA_DIR / f"hat2023_qa_sheet{si//25 + 1}.jpg"
        cv_im.save(out_q, quality=92)
        print("Saved QA sheet:", out_q, flush=True)


if __name__ == "__main__":
    main()
