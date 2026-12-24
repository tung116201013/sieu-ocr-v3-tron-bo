#!/usr/bin/env python3
"""Run Tesseract vie+eng teacher OCR on pages 1-20 of toan11_tap1_kntt.pdf.
Extracts line crops, confidence scores, and flags low-confidence lines for review.
"""
import argparse
import csv
import io
import json
import os
import random
import subprocess
import unicodedata
from collections import defaultdict
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--src-dir", default="04-du-lieu/pdf-dataset-v4-7pdfs/scanned_pages")
parser.add_argument("--out-dir", default="04-du-lieu/toan11-teacher-20pages")
parser.add_argument("--start-page", type=int, default=1)
parser.add_argument("--end-page", type=int, default=20)
parser.add_argument("--start-idx", type=int, default=532)
args = parser.parse_args()

SRC_DIR = args.src_dir
OUT_DIR = args.out_dir
IMG_DIR = os.path.join(OUT_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)

START_PAGE = args.start_page
START_IDX = args.start_idx
END_IDX = START_IDX + (args.end_page - args.start_page)


def clean(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s).split()).strip()


all_lines = []
idx = 0
per_page = []

for page_num, file_idx in enumerate(range(START_IDX, END_IDX + 1), start=START_PAGE):
    page_path = os.path.join(SRC_DIR, f"{file_idx:04d}.png")
    if not os.path.exists(page_path):
        print(f"[SKIP] Missing {page_path}")
        continue

    img = Image.open(page_path).convert("RGB")
    pw, ph = img.size

    tsv = subprocess.check_output(
        ["tesseract", page_path, "stdout", "-l", "vie+eng", "--psm", "3", "tsv"],
        stderr=subprocess.DEVNULL,
    ).decode("utf-8", "ignore")

    reader = csv.DictReader(io.StringIO(tsv), delimiter="\t")
    groups = defaultdict(list)
    for row in reader:
        if row.get("level") != "5":
            continue
        txt = (row.get("text") or "").strip()
        if not txt:
            continue
        try:
            conf = float(row.get("conf", -1))
            l, t, w, h = int(row["left"]), int(row["top"]), int(row["width"]), int(row["height"])
        except Exception:
            continue
        if conf < 0 or w <= 0 or h <= 0:
            continue
        key = (int(row["block_num"]), int(row["par_num"]), int(row["line_num"]))
        groups[key].append((l, t, l + w, t + h, conf, txt))

    page_total = 0
    page_low = 0
    for key in sorted(groups.keys()):
        items = groups[key]
        text = clean(" ".join(x[5] for x in items))
        if len(text) < 2:
            continue
        x0 = max(0, min(x[0] for x in items) - 4)
        y0 = max(0, min(x[1] for x in items) - 3)
        x1 = min(pw, max(x[2] for x in items) + 4)
        y1 = min(ph, max(x[3] for x in items) + 3)
        if x1 - x0 < 12 or y1 - y0 < 10:
            continue
        mean_conf = sum(x[4] for x in items) / len(items)
        needs_review = mean_conf < 75.0

        idx += 1
        rel = f"images/{idx:05d}.png"
        crop = img.crop((x0, y0, x1, y1))
        crop.save(os.path.join(OUT_DIR, rel))

        rec = {
            "id": idx,
            "pdf": "toan11_tap1_kntt.pdf",
            "page": page_num,
            "source_image": f"scanned_pages/{file_idx:04d}.png",
            "image": rel,
            "bbox": [x0, y0, x1, y1],
            "text": text,
            "conf": round(mean_conf, 2),
            "needs_review": needs_review,
        }
        all_lines.append(rec)
        page_total += 1
        if needs_review:
            page_low += 1

    per_page.append({"page": page_num, "source": f"{file_idx:04d}.png", "lines": page_total, "low_conf": page_low})
    print(f"Page {page_num:2d} ({file_idx:04d}.png): {page_total:3d} lines ({page_low:2d} low conf)")

with open(os.path.join(OUT_DIR, "lines.jsonl"), "w", encoding="utf-8") as f:
    for r in all_lines:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

low_lines = [r for r in all_lines if r["needs_review"]]
with open(os.path.join(OUT_DIR, "low_conf_lines.jsonl"), "w", encoding="utf-8") as f:
    for r in low_lines:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# Train/val split using clean (non-low-conf) lines
clean_lines = [r for r in all_lines if not r["needs_review"] and len(r["text"]) <= 120]
random.seed(42)
random.shuffle(clean_lines)
val_n = max(1, int(len(clean_lines) * 0.1))
val_set = clean_lines[:val_n]
train_set = clean_lines[val_n:]

with open(os.path.join(OUT_DIR, "train.txt"), "w", encoding="utf-8") as f:
    for r in train_set:
        f.write(f"{r['image']}\t{r['text']}\n")

with open(os.path.join(OUT_DIR, "val.txt"), "w", encoding="utf-8") as f:
    for r in val_set:
        f.write(f"{r['image']}\t{r['text']}\n")

stats = {
    "pdf": "toan11_tap1_kntt.pdf",
    "pages_processed": len(per_page),
    "total_lines": len(all_lines),
    "clean_lines": len(clean_lines),
    "low_conf_lines": len(low_lines),
    "train_samples": len(train_set),
    "val_samples": len(val_set),
    "per_page": per_page,
}
with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)

print("\nDONE:", json.dumps({k: v for k, v in stats.items() if k != "per_page"}, ensure_ascii=False))
