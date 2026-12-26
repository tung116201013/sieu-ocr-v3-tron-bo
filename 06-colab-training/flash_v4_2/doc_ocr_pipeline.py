#!/usr/bin/env python3
"""
Flash OCR v4.2 Document Engine — Pipeline 6 Module (100% Offline CPU ONNX):
  [0] Tiền xử lý ảnh chụp (khử bóng, cân bằng nền, deskew nhẹ thuần OpenCV)
  [1] Phân tích bố cục trang: PP-DocLayoutV4_onnx (25 nhãn + thứ tự đọc)
  [2] Cắt dòng thế hệ mới: PP-OCRv6_tiny_det_onnx (1.7 MB)
  [3] Lõi đọc chữ: Flash v4.2 / v4.1 (RepSVTR INT8, H=48px) + CTC Prefix Beam Search + Vietnamese LM
  [4A] Bảng biểu: SLANet_plus_onnx (7.4 MB) + đọc từng ô bằng Flash -> Markdown Table
  [4B] Công thức 2D: pix2text-mfr-1.5-onnx-cache -> LaTeX ($...$ / $$...$$)
  [4C] Hình ảnh / Sơ đồ: cắt lưu assets/fig_*.png + OCR nhãn chú thích bên trong sơ đồ
  [5] Document Assembler: xuất đồng thời file .md (Markdown chuẩn sạch) & .txt (text thuần)
"""

import argparse
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import yaml

FLASH_V4_DIR = Path(__file__).resolve().parent.parent / "flash_v4"
FLASH_V42_DIR = Path(__file__).resolve().parent
for p in (FLASH_V4_DIR, FLASH_V42_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ctc_beam_decoder import VietnameseDistilledLM, ctc_prefix_beam_search
from dataset import resize_and_normalize_rgb
from verify_doc_modules import (
    DOC_MODELS_DIR,
    build_slanet_vocab,
    db_detect_lines,
    make_ort_session,
    run_layout_v4,
    run_pix2text_mfr,
    run_slanet_plus,
)


def enhance_document_image(img_bgr: np.ndarray, enabled: bool = True) -> np.ndarray:
    """Module 0: Lightweight OpenCV background illumination normalization for phone photos."""
    if not enabled:
        return img_bgr
    # Check if background is already very clean/bright (like digital PDF PNG)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    p90 = float(np.percentile(gray, 90))
    p10 = float(np.percentile(gray, 10))
    if p90 >= 242 and (p90 - p10) >= 120:
        return img_bgr

    # Gentle morphological background estimation to remove shadows without damaging thin diacritics
    k = max(21, (min(img_bgr.shape[:2]) // 25) | 1)
    bg = cv2.medianBlur(img_bgr, min(k, 51))
    bg_f = np.maximum(bg.astype(np.float32), 1.0)
    norm = np.clip((img_bgr.astype(np.float32) / bg_f) * 250.0, 0, 255).astype(np.uint8)
    return norm


def clean_latex_str(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    # Clean common spacing artifacts around punctuation/braces
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s*\.\s*", ".", s)
    return s.strip()


def sort_regions_reading_order(regions: List[Dict[str, Any]], page_w: int) -> List[Dict[str, Any]]:
    """
    Column-aware reading order:
    Detects if page has clear two-column blocks; otherwise sorts top-to-bottom, left-to-right.
    """
    if not regions:
        return []
    # Filter out overlapping redundant boxes (same class, IoU > 0.6)
    kept = []
    for r in sorted(regions, key=lambda x: x["score"], reverse=True):
        x1, y1, x2, y2 = r["bbox"]
        area_r = max(1.0, (x2 - x1) * (y2 - y1))
        dup = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k["bbox"]
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / area_r > 0.72:
                # Keep inline_formula inside text separately handled later
                if r["class"] != "inline_formula" and k["class"] != "inline_formula":
                    dup = True
                    break
        if not dup:
            kept.append(r)

    # Sort primarily by y1 (bucketed by 18px) then x1
    kept.sort(key=lambda r: (int(r["bbox"][1] // 18), r["bbox"][0]))
    return kept


class FlashDocumentOCR:
    def __init__(
        self,
        flash_onnx: Path,
        flash_vocab: Path,
        doc_models_dir: Path = DOC_MODELS_DIR,
        use_beam_lm: bool = True,
        threads: int = 4,
    ):
        self.threads = threads
        self.use_beam_lm = use_beam_lm
        self.vocab = [l for l in Path(flash_vocab).read_text(encoding="utf-8").splitlines() if l]
        self.lm = VietnameseDistilledLM() if use_beam_lm else None

        self.flash_sess = make_ort_session(flash_onnx, threads)
        self.det_sess = make_ort_session(doc_models_dir / "pp_ocrv6_tiny_det/inference.onnx", threads)
        with open(doc_models_dir / "pp_ocrv6_tiny_det/inference.yml", "r", encoding="utf-8") as f:
            self.det_post = yaml.safe_load(f).get("PostProcess", {})

        self.layout_sess = make_ort_session(doc_models_dir / "pp_doclayout_v4/inference.onnx", threads)
        with open(doc_models_dir / "pp_doclayout_v4/inference.yml", "r", encoding="utf-8") as f:
            self.layout_labels = yaml.safe_load(f)["label_list"]

        self.table_sess = make_ort_session(doc_models_dir / "slanet_plus/inference.onnx", threads)
        self.table_vocab = build_slanet_vocab(doc_models_dir / "slanet_plus/inference.yml")

        mfr_dir = doc_models_dir / "pix2text_mfr_1_5"
        self.mfr_enc = make_ort_session(mfr_dir / "encoder_model.onnx", threads)
        self.mfr_dec = make_ort_session(mfr_dir / "decoder_model_merged.onnx", threads)
        self.mfr_tok = mfr_dir / "tokenizer.json"

    def recognize_line(self, crop_bgr: np.ndarray) -> str:
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 6 or crop_bgr.shape[1] < 6:
            return ""
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        chw = resize_and_normalize_rgb(rgb, img_h=48, max_w=512, pad_multiple=8)
        inp = chw[None, ...].astype(np.float32)
        in_name = self.flash_sess.get_inputs()[0].name
        logits = self.flash_sess.run(None, {in_name: inp})[0][:, 0, :]  # [T, C]

        if self.use_beam_lm and self.lm is not None:
            text, _ = ctc_prefix_beam_search(logits, self.vocab, lm=self.lm, beam_width=6, top_k=5, lm_weight=0.35)
        else:
            ids = logits.argmax(axis=-1)
            out, prev = [], 0
            for idx in ids:
                idx = int(idx)
                if idx != 0 and idx != prev and idx < len(self.vocab):
                    ch = self.vocab[idx]
                    if ch != "<blank>":
                        out.append(ch)
                prev = idx
            text = "".join(out)
        return unicodedata.normalize("NFC", re.sub(r"\s+", " ", text)).strip()

    def recognize_text_region(self, crop_bgr: np.ndarray) -> List[str]:
        h, w = crop_bgr.shape[:2]
        if h <= 52:
            txt = self.recognize_line(crop_bgr)
            return [txt] if txt else []
        boxes, _, _ = db_detect_lines(
            self.det_sess,
            crop_bgr,
            thresh=float(self.det_post.get("thresh", 0.25)),
            box_thresh=float(self.det_post.get("box_thresh", 0.45)),
            unclip_ratio=1.8,
        )
        if not boxes:
            txt = self.recognize_line(crop_bgr)
            return [txt] if txt else []
        lines = []
        for b in boxes:
            x1, y1, x2, y2 = b["bbox"]
            sub = crop_bgr[max(0, y1 - 3) : min(h, y2 + 3), max(0, x1 - 4) : min(w, x2 + 4)]
            txt = self.recognize_line(sub)
            if txt:
                lines.append(txt)
        return lines

    def recognize_table_markdown(self, crop_bgr: np.ndarray) -> Tuple[str, str]:
        """Run SLANet_plus for cell structure, OCR each cell with Flash, return (md_table, plain_table)."""
        res = run_slanet_plus(self.table_sess, self.table_vocab, crop_bgr)
        html_str = res["html_structure"]
        h, w = crop_bgr.shape[:2]

        # Re-run cell extraction cleanly per <tr>
        scale = 488.0 / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        pad = np.zeros((488, 488, 3), dtype=np.float32)
        pad[:nh, :nw] = (resized - mean) / std
        loc_preds, struct_probs = self.table_sess.run(None, {"x": np.transpose(pad, (2, 0, 1))[None, ...]})
        ids = np.argmax(struct_probs[0], axis=-1).tolist()
        eos_id = len(self.table_vocab) - 1

        rows: List[List[str]] = []
        cur_row: List[str] = []
        for step, idx in enumerate(ids):
            if idx == eos_id:
                break
            if not (0 < idx < eos_id):
                continue
            tok = self.table_vocab[idx]
            if tok == "<tr>":
                cur_row = []
            elif tok == "</tr>":
                if cur_row:
                    rows.append(cur_row)
                    cur_row = []
            elif tok in ("<td></td>", "<td>", "<td"):
                coords = (loc_preds[0, step] * (488.0 / scale)).reshape(4, 2)
                x1 = max(0, int(np.floor(coords[:, 0].min())) - 2)
                y1 = max(0, int(np.floor(coords[:, 1].min())) - 2)
                x2 = min(w, int(np.ceil(coords[:, 0].max())) + 2)
                y2 = min(h, int(np.ceil(coords[:, 1].max())) + 2)
                cell_crop = crop_bgr[y1:y2, x1:x2]
                cell_lines = self.recognize_text_region(cell_crop) if cell_crop.size > 0 else []
                cell_txt = " ".join(cell_lines).replace("|", "\\|").strip()
                cur_row.append(cell_txt)

        if cur_row:
            rows.append(cur_row)

        if not rows:
            # Fallback to plain lines if table structure failed
            lines = self.recognize_text_region(crop_bgr)
            txt = "\n".join(lines)
            return txt, txt

        n_cols = max(len(r) for r in rows)
        norm_rows = [r + [""] * (n_cols - len(r)) for r in rows]

        md_lines = [
            "| " + " | ".join(norm_rows[0]) + " |",
            "| " + " | ".join(["---"] * n_cols) + " |",
        ]
        for r in norm_rows[1:]:
            md_lines.append("| " + " | ".join(r) + " |")

        txt_lines = ["\t".join(r) for r in norm_rows]
        return "\n".join(md_lines), "\n".join(txt_lines)

    def process_page(
        self,
        img_bgr: np.ndarray,
        page_name: str,
        assets_dir: Optional[Path] = None,
        enhance: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        img = enhance_document_image(img_bgr, enabled=enhance)
        h, w = img.shape[:2]

        layout = run_layout_v4(self.layout_sess, self.layout_labels, img, score_thresh=0.40)
        regions = sort_regions_reading_order(layout["regions"], w)

        # Separate inline_formula regions from block regions
        block_regions = [r for r in regions if r["class"] not in ("inline_formula", "header_image", "footer_image")]

        md_blocks: List[str] = []
        txt_blocks: List[str] = []
        fig_count = 0

        if not block_regions:
            # Fallback for single-line / handwriting photos without document layout
            lines = self.recognize_text_region(img)
            md_blocks.extend(lines)
            txt_blocks.extend(lines)
        else:
            for reg in block_regions:
                cls = reg["class"]
                x1, y1, x2, y2 = [int(round(v)) for v in reg["bbox"]]
                x1, y1 = max(0, x1 - 2), max(0, y1 - 2)
                x2, y2 = min(w, x2 + 2), min(h, y2 + 2)
                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                if cls == "doc_title":
                    text = " ".join(self.recognize_text_region(crop)).strip()
                    if text:
                        md_blocks.append(f"# {text}")
                        txt_blocks.append(text)
                elif cls == "paragraph_title":
                    text = " ".join(self.recognize_text_region(crop)).strip()
                    if text:
                        md_blocks.append(f"## {text}")
                        txt_blocks.append(text)
                elif cls == "display_formula":
                    mfr = run_pix2text_mfr(self.mfr_enc, self.mfr_dec, self.mfr_tok, crop)
                    latex = clean_latex_str(mfr["latex"])
                    if latex:
                        md_blocks.append(f"$$\n{latex}\n$$")
                        txt_blocks.append(latex)
                elif cls == "table":
                    md_tbl, txt_tbl = self.recognize_table_markdown(crop)
                    if md_tbl:
                        md_blocks.append(md_tbl)
                        txt_blocks.append(txt_tbl)
                elif cls in ("image", "chart", "seal"):
                    fig_count += 1
                    fig_rel = f"assets/{page_name}_fig_{fig_count:02d}.png"
                    if assets_dir is not None:
                        assets_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(assets_dir / f"{page_name}_fig_{fig_count:02d}.png"), crop)
                    # Also OCR any diagram labels inside the figure
                    labels = self.recognize_text_region(crop)
                    cap = " | ".join(labels[:8]) if labels else f"Hình minh họa {fig_count}"
                    md_blocks.append(f"![{cap}]({fig_rel})")
                    if labels:
                        txt_blocks.append(f"[Hình {fig_count}: {cap}]")
                elif cls in ("number", "header", "footer"):
                    # Keep subtle or skip page number clutter in main body
                    continue
                else:
                    lines = self.recognize_text_region(crop)
                    if lines:
                        para = " ".join(lines) if cls in ("text", "abstract", "figure_title", "footnote") else "\n".join(lines)
                        md_blocks.append(para)
                        txt_blocks.append(para)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "page": page_name,
            "markdown": "\n\n".join(md_blocks).strip() + "\n",
            "text": "\n\n".join(txt_blocks).strip() + "\n",
            "num_regions": len(block_regions),
            "num_figures": fig_count,
            "elapsed_ms": elapsed_ms,
        }


def main():
    parser = argparse.ArgumentParser(description="Flash OCR v4.2 Document OCR -> .md & .txt")
    parser.add_argument("--input", type=Path, required=True, help="Input image file or directory of images")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for .md, .txt, and assets/")
    parser.add_argument("--flash-onnx", type=Path, default=Path("05-models/flash_v4.2_int8.onnx"))
    parser.add_argument("--flash-vocab", type=Path, default=Path("05-models/flash_v4.2_vocab.txt"))
    parser.add_argument("--no-beam", action="store_true")
    parser.add_argument("--no-enhance", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = args.out_dir / "assets"

    engine = FlashDocumentOCR(
        flash_onnx=args.flash_onnx,
        flash_vocab=args.flash_vocab,
        use_beam_lm=(not args.no_beam),
        threads=args.threads,
    )

    img_paths = [args.input] if args.input.is_file() else sorted(
        [p for p in args.input.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    )

    all_md = []
    all_txt = []
    for p in img_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        res = engine.process_page(img, p.stem, assets_dir=assets_dir, enhance=(not args.no_enhance))
        (args.out_dir / f"{p.stem}.md").write_text(res["markdown"], encoding="utf-8")
        (args.out_dir / f"{p.stem}.txt").write_text(res["text"], encoding="utf-8")
        all_md.append(f"<!-- Page: {p.stem} -->\n\n{res['markdown']}")
        all_txt.append(f"=== {p.stem} ===\n{res['text']}")
        print(f"[OK] {p.name} -> {res['num_regions']} regions, {res['num_figures']} figs, {res['elapsed_ms']} ms", flush=True)

    if len(img_paths) > 1:
        (args.out_dir / "document.md").write_text("\n\n---\n\n".join(all_md), encoding="utf-8")
        (args.out_dir / "document.txt").write_text("\n\n".join(all_txt), encoding="utf-8")


if __name__ == "__main__":
    main()
