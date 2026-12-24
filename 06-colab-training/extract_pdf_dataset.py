#!/usr/bin/env python3
"""
Trích xuất toàn diện dữ liệu huấn luyện từ PDF cho Siêu OCR v4:
  - Dòng chữ in (text lines): images/ + train.txt / val.txt
  - Dòng công thức (formulas): formulas/ + formulas.jsonl
  - Bảng biểu (tables): tables/ + tables.jsonl
  - Hình ảnh & sơ đồ (figures): figures/ + figures.jsonl
  - Trang scan / viết tay không có text layer: scanned_pages/ + scanned_pages.jsonl
"""
import argparse
import glob
import json
import os
import random
import re
import unicodedata
import pymupdf
from PIL import Image

MATH_RE = re.compile(r"[=+\-×÷±≈≠≤≥∞∑∫√πλαβγΔωφθμΩ°^]|(?:\b\d+[,.]\d+\b)|(?:\b(?:sin|cos|tan|cot|log|ln)\b)")


def clean_line_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_usable_line(text: str, min_len: int = 3, max_len: int = 80) -> bool:
    if len(text) < min_len or len(text) > max_len:
        return False
    alnum = sum(1 for c in text if c.isalnum())
    if alnum < 2:
        return False
    if "...." in text or "____" in text:
        return False
    return True


def is_formula_like(text: str) -> bool:
    return bool(MATH_RE.search(text)) and sum(1 for c in text if c.isdigit() or c in "=+-×÷√πλαβγΔωφθμ°^/") >= 2


def extract_from_pdfs(
    pdf_dir: str,
    out_dir: str,
    zoom: float = 2.0,
    max_lines_per_pdf: int = 400,
    val_ratio: float = 0.1,
    seed: int = 42,
):
    img_dir = os.path.join(out_dir, "images")
    formula_dir = os.path.join(out_dir, "formulas")
    table_dir = os.path.join(out_dir, "tables")
    figure_dir = os.path.join(out_dir, "figures")
    scanned_dir = os.path.join(out_dir, "scanned_pages")
    for d in (img_dir, formula_dir, table_dir, figure_dir, scanned_dir):
        os.makedirs(d, exist_ok=True)

    pdf_files = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))
    if not pdf_files:
        raise FileNotFoundError(f"Không tìm thấy file PDF nào trong {pdf_dir}")

    samples = []
    formulas_meta = []
    tables_meta = []
    figures_meta = []
    scanned_meta = []
    idx = f_idx = t_idx = g_idx = s_idx = 0
    per_pdf = {}

    for pdf_path in pdf_files:
        name = os.path.basename(pdf_path)
        doc = pymupdf.open(pdf_path)
        counts = {"text_lines": 0, "formulas": 0, "tables": 0, "figures": 0, "scanned_pages": 0}

        for page_num, page in enumerate(doc):
            raw_text = page.get_text("text").strip()
            mat = pymupdf.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            page_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            pw, ph = page_img.size

            # 1) Trang scan / viết tay (không có lớp text)
            if len(raw_text) < 20:
                s_idx += 1
                rel = f"scanned_pages/{s_idx:04d}.png"
                page_img.save(os.path.join(out_dir, rel))
                scanned_meta.append({"image": rel, "pdf": name, "page": page_num + 1, "type": "scanned_or_handwriting"})
                counts["scanned_pages"] += 1
                continue

            # 2) Hình ảnh / sơ đồ nhúng
            seen_xrefs = set()
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    base_img = doc.extract_image(xref)
                    w, h = base_img.get("width", 0), base_img.get("height", 0)
                    if w < 64 or h < 64:
                        continue
                    ext = base_img.get("ext", "png")
                    g_idx += 1
                    rel = f"figures/{g_idx:04d}.{ext}"
                    with open(os.path.join(out_dir, rel), "wb") as f:
                        f.write(base_img["image"])
                    figures_meta.append({"image": rel, "pdf": name, "page": page_num + 1, "width": w, "height": h})
                    counts["figures"] += 1
                except Exception:
                    continue

            # 3) Bảng biểu (PyMuPDF find_tables)
            try:
                tables = page.find_tables()
                for tbl in getattr(tables, "tables", []):
                    x0, y0, x1, y1 = tbl.bbox
                    cx0, cy0 = max(0, int(x0 * zoom) - 4), max(0, int(y0 * zoom) - 4)
                    cx1, cy1 = min(pw, int(x1 * zoom) + 4), min(ph, int(y1 * zoom) + 4)
                    if cx1 - cx0 < 40 or cy1 - cy0 < 30:
                        continue
                    t_idx += 1
                    rel = f"tables/{t_idx:04d}.png"
                    page_img.crop((cx0, cy0, cx1, cy1)).save(os.path.join(out_dir, rel))
                    rows = tbl.extract() or []
                    tables_meta.append({"image": rel, "pdf": name, "page": page_num + 1, "rows": rows})
                    counts["tables"] += 1
            except Exception:
                pass

            # 4) Dòng chữ in & công thức
            if counts["text_lines"] < max_lines_per_pdf:
                d = page.get_text("dict")
                for b in d.get("blocks", []):
                    if b.get("type") != 0:
                        continue
                    for line in b.get("lines", []):
                        if counts["text_lines"] >= max_lines_per_pdf:
                            break
                        raw = "".join(s.get("text", "") for s in line.get("spans", []))
                        txt = clean_line_text(raw)
                        if not is_usable_line(txt):
                            continue
                        bbox = line.get("bbox")
                        if not bbox:
                            continue
                        x0, y0, x1, y1 = bbox
                        if (x1 - x0) < 20 or (y1 - y0) < 6 or (y1 - y0) > 60:
                            continue
                        cx0, cy0 = max(0, int(x0 * zoom) - 3), max(0, int(y0 * zoom) - 2)
                        cx1, cy1 = min(pw, int(x1 * zoom) + 3), min(ph, int(y1 * zoom) + 2)
                        if cx1 - cx0 < 16 or cy1 - cy0 < 10:
                            continue
                        crop = page_img.crop((cx0, cy0, cx1, cy1))
                        idx += 1
                        rel_path = f"images/{idx:06d}.png"
                        crop.save(os.path.join(out_dir, rel_path))
                        samples.append((rel_path, txt))
                        counts["text_lines"] += 1

                        if is_formula_like(txt):
                            f_idx += 1
                            f_rel = f"formulas/{f_idx:04d}.png"
                            crop.save(os.path.join(out_dir, f_rel))
                            formulas_meta.append({"image": f_rel, "text": txt, "pdf": name, "page": page_num + 1})
                            counts["formulas"] += 1

        per_pdf[name] = counts
        print(f"[{name}] {counts}")

    rng = random.Random(seed)
    rng.shuffle(samples)
    n_val = max(1, int(len(samples) * val_ratio)) if len(samples) >= 10 else 0
    val_samples = samples[:n_val]
    train_samples = samples[n_val:]

    with open(os.path.join(out_dir, "train.txt"), "w", encoding="utf-8") as f:
        for rel, txt in train_samples:
            f.write(f"{rel}\t{txt}\n")
    with open(os.path.join(out_dir, "val.txt"), "w", encoding="utf-8") as f:
        for rel, txt in val_samples:
            f.write(f"{rel}\t{txt}\n")

    for fname, data in (
        ("formulas.jsonl", formulas_meta),
        ("tables.jsonl", tables_meta),
        ("figures.jsonl", figures_meta),
        ("scanned_pages.jsonl", scanned_meta),
    ):
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats = {
        "text_lines_total": len(samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "formulas": len(formulas_meta),
        "tables": len(tables_meta),
        "figures": len(figures_meta),
        "scanned_pages": len(scanned_meta),
        "per_pdf": per_pdf,
    }
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("HOÀN TẤT:", json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--zoom", type=float, default=2.0)
    ap.add_argument("--max-lines-per-pdf", type=int, default=400)
    args = ap.parse_args()
    extract_from_pdfs(args.pdf_dir, args.out_dir, zoom=args.zoom, max_lines_per_pdf=args.max_lines_per_pdf)
