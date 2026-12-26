#!/usr/bin/env python3
"""
Flash OCR v4.2 Document Engine — Pipeline Đa Module (100% Offline CPU ONNX):
  [0]  Tiền xử lý ảnh chụp (khử bóng, cân bằng nền thuần OpenCV)
  [0A] Phát hiện hướng trang: PP-LCNet_x1_0_doc_ori_onnx (0° / 90° / 180° / 270°)
  [0B] Nắn phẳng trang sách cong: UVDoc_onnx (bật qua --unwarp hoặc tự động --auto-unwarp)
  [1]  Phân tích bố cục trang: PP-DocLayoutV4_onnx (25 nhãn + thứ tự đọc + deformation)
  [2]  Cắt dòng thế hệ mới: PP-OCRv6_tiny_det_onnx (1.7 MB)
  [2B] Kiểm tra hướng dòng: PP-LCNet_x0_25_textline_ori_onnx (0° / 180°)
  [3]  Lõi đọc chữ: Flash v4.2 / v4.1 (RepSVTR INT8, H=48px) + CTC Prefix Beam Search + Vietnamese LM
  [4A] Bảng biểu: SLANet_plus_onnx (7.4 MB) + đọc từng ô bằng Flash / MFR -> Markdown Table
  [4B] Công thức 2D: pix2text-mfr-1.5-onnx-cache -> LaTeX ($...$ / $$...$$)
  [4C] Hình ảnh / Sơ đồ: cắt lưu assets/fig_*.png + OCR nhãn chú thích bên trong sơ đồ
  [4D] Inline Formula Merger: ghép trái→phải chữ (Flash) + công thức nội dòng ($...$ từ MFR) trong text & ô bảng
  [5]  Document Assembler: xuất đồng thời file .md (Markdown chuẩn sạch) & .txt (text thuần)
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

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def enhance_document_image(img_bgr: np.ndarray, enabled: bool = True) -> np.ndarray:
    """Module 0: Lightweight OpenCV background illumination normalization for phone photos."""
    if not enabled:
        return img_bgr
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    p90 = float(np.percentile(gray, 90))
    p10 = float(np.percentile(gray, 10))
    if p90 >= 242 and (p90 - p10) >= 120:
        return img_bgr

    k = max(21, (min(img_bgr.shape[:2]) // 25) | 1)
    bg = cv2.medianBlur(img_bgr, min(k, 51))
    bg_f = np.maximum(bg.astype(np.float32), 1.0)
    norm = np.clip((img_bgr.astype(np.float32) / bg_f) * 250.0, 0, 255).astype(np.uint8)
    return norm


def run_doc_orientation(
    sess: ort.InferenceSession,
    labels: List[str],
    img_bgr: np.ndarray,
    conf_thresh: float = 0.75,
) -> Tuple[np.ndarray, str, float]:
    """
    Module 0A: PP-LCNet_x1_0_doc_ori_onnx (0 / 90 / 180 / 270).
    Preprocessing per inference.yml: ResizeImage(resize_short=256) -> CropImage(224) -> RGB ImageNet norm.
    """
    h, w = img_bgr.shape[:2]
    if h < 8 or w < 8:
        return img_bgr, "0", 1.0

    scale = 256.0 / float(max(1, min(h, w)))
    nh, nw = max(224, int(round(h * scale))), max(224, int(round(w * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    y0 = max(0, (nh - 224) // 2)
    x0 = max(0, (nw - 224) // 2)
    crop = resized[y0 : y0 + 224, x0 : x0 + 224]
    if crop.shape[0] != 224 or crop.shape[1] != 224:
        crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    inp = np.transpose(norm, (2, 0, 1))[None, ...]

    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: inp})[0][0].astype(np.float32)
    if abs(float(out.sum()) - 1.0) > 1e-2:
        ex = np.exp(out - out.max())
        probs = ex / np.sum(ex)
    else:
        probs = out

    pred_idx = int(np.argmax(probs))
    angle = str(labels[pred_idx]) if 0 <= pred_idx < len(labels) else "0"
    conf = float(probs[pred_idx])

    if conf >= conf_thresh and angle != "0":
        if angle == "90":
            return cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE), angle, conf
        if angle == "180":
            return cv2.rotate(img_bgr, cv2.ROTATE_180), angle, conf
        if angle == "270":
            return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE), angle, conf
    return img_bgr, angle, conf


def run_uvdoc_dewarp(
    sess: ort.InferenceSession,
    img_bgr: np.ndarray,
    max_side: int = 1600,
) -> np.ndarray:
    """
    Module 0B: UVDoc_onnx page dewarping.
    Input: RGB float32 [1, 3, H, W] in [0, 1]; Output: RGB float32 [1, 3, H, W] in [0, 1].
    Handles arbitrary image shapes safely by bounding max_side and padding tiny inputs.
    """
    h, w = img_bgr.shape[:2]
    if h < 4 or w < 4:
        return img_bgr

    work = img_bgr
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        work = cv2.resize(work, (max(64, int(round(w * scale))), max(64, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

    wh, ww = work.shape[:2]
    pad_h = max(0, 64 - wh)
    pad_w = max(0, 64 - ww)
    if pad_h > 0 or pad_w > 0:
        work = cv2.copyMakeBorder(work, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)

    rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = np.transpose(rgb, (2, 0, 1))[None, ...]
    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: inp})[0][0]  # [3, H, W]
    out_hwc = np.clip(np.transpose(out, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(out_hwc, cv2.COLOR_RGB2BGR)
    if pad_h > 0 or pad_w > 0:
        out_bgr = out_bgr[:wh, :ww]
    return out_bgr


def should_auto_unwarp(deformation: List[float], ori_conf: float) -> bool:
    """Decide whether PP-DocLayoutV4 deformation or orientation ambiguity warrants UVDoc dewarping."""
    if not deformation or len(deformation) < 5:
        return False
    skew_x, _, skew_y, curve_a, curve_b = [float(v) for v in deformation[:5]]
    if abs(curve_a) > 0.015 or abs(curve_b) > 0.015:
        return True
    if abs(skew_x) > 2.5 or abs(skew_y) > 2.5:
        return True
    if ori_conf < 0.85 and (abs(skew_x) > 1.5 or abs(curve_a) > 0.008 or abs(curve_b) > 0.008):
        return True
    return False


def check_textline_orientation(
    sess: ort.InferenceSession,
    labels: List[str],
    crop_bgr: np.ndarray,
    conf_thresh: float = 0.85,
) -> Tuple[np.ndarray, bool, float]:
    """
    Module 2B: PP-LCNet_x0_25_textline_ori_onnx (0_degree / 180_degree).
    Preprocessing per inference.yml: Resize([160, 80]) -> RGB ImageNet norm.
    """
    h, w = crop_bgr.shape[:2]
    if h < 8 or w < 12:
        return crop_bgr, False, 1.0

    resized = cv2.resize(crop_bgr, (160, 80), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    inp = np.transpose(norm, (2, 0, 1))[None, ...]

    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: inp})[0][0].astype(np.float32)
    if abs(float(out.sum()) - 1.0) > 1e-2:
        ex = np.exp(out - out.max())
        probs = ex / np.sum(ex)
    else:
        probs = out

    idx_180 = 1
    for i, lb in enumerate(labels):
        if "180" in str(lb):
            idx_180 = i
            break
    prob_180 = float(probs[idx_180]) if idx_180 < len(probs) else 0.0
    if prob_180 >= conf_thresh:
        return cv2.rotate(crop_bgr, cv2.ROTATE_180), True, prob_180
    return crop_bgr, False, float(probs[int(np.argmax(probs))])


def clean_latex_str(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    # Strip accidental \fbox { ... } wrapper from border lines
    m_fbox = re.fullmatch(r"\\fbox\s*\{(.*)\}", s)
    if m_fbox:
        s = m_fbox.group(1).strip()
    # Normalize spaced \operatorname { s i n } etc.
    for fn in ("sin", "cos", "tan", "cot", "log", "ln", "lim", "max", "min"):
        spaced = r"\s*".join(list(fn))
        s = re.sub(rf"\\operatorname\s*\{{\s*{spaced}\s*\}}", rf"\\{fn}", s)
    # Tighten spaces inside braces/brackets and before punctuation
    s = re.sub(r"\{\s+", "{", s)
    s = re.sub(r"\s+\}", "}", s)
    s = re.sub(r"\s+([,.;:)!?])", r"\1", s)
    s = re.sub(r"([(\[])\s+", r"\1", s)
    s = re.sub(r",\s+", ", ", s)
    # Simplify redundant outer braces around \frac in "-{\frac{a}{b}}" or stray leading "^{...}" with no base
    s = re.sub(r"^\^\s*\{(.*)\}$", r"\1", s)
    s = re.sub(r"^-\s*\{(\\frac\{.*?\})\}$", r"-\1", s)
    s = re.sub(r"(\\(?:frac|sqrt))\s+\{", r"\1{", s)
    s = re.sub(r"\}\s+\{", "}{", s)
    return s.strip()


def _bbox_area(b: Tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _bbox_inter(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def dedup_inline_formulas(formulas: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate overlapping inline_formula detections cleanly."""
    if not formulas:
        return []
    ordered = sorted(formulas, key=lambda x: x["score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for f in ordered:
        fb = tuple(f["bbox"])
        fa = max(1.0, _bbox_area(fb))
        replaced = False
        dup = False
        for idx, k in enumerate(kept):
            kb = tuple(k["bbox"])
            ka = max(1.0, _bbox_area(kb))
            inter = _bbox_inter(fb, kb)
            iou = inter / max(1.0, fa + ka - inter)
            if iou > 0.40 or inter / fa > 0.70 or inter / ka > 0.70:
                # If scores are nearly tied and new box cleanly encompasses kept box without bloating
                if abs(f["score"] - k["score"]) < 0.05 and inter / ka >= 0.85 and fa <= 1.85 * ka:
                    kept[idx] = f
                    replaced = True
                dup = True
                break
        if not dup and not replaced:
            kept.append(f)
    kept.sort(key=lambda r: (int(r["bbox"][1] // 14), r["bbox"][0]))
    return kept


def sort_regions_reading_order(regions: List[Dict[str, Any]], page_w: int) -> List[Dict[str, Any]]:
    """
    Column-aware reading order:
    Filters overlapping redundant non-formula blocks and sorts top-to-bottom, left-to-right.
    """
    if not regions:
        return []
    kept = []
    for r in sorted(regions, key=lambda x: x["score"], reverse=True):
        x1, y1, x2, y2 = r["bbox"]
        area_r = max(1.0, (x2 - x1) * (y2 - y1))
        dup = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k["bbox"]
            inter = max(0.0, min(x2, kx2) - max(x1, kx1)) * max(0.0, min(y2, ky2) - max(y1, ky1))
            if inter / area_r > 0.72:
                if r["class"] != "inline_formula" and k["class"] != "inline_formula":
                    dup = True
                    break
        if not dup:
            kept.append(r)

    kept.sort(key=lambda r: (int(r["bbox"][1] // 18), r["bbox"][0]))
    return kept


def _clean_table_cell_borders(cell_bgr: np.ndarray) -> Optional[np.ndarray]:
    """
    Remove outer grid border lines from SLANet cell crop so Flash & MFR don't read borders as chars/\\fbox.
    Returns border-cleaned inner crop, or None if cell is blank.
    """
    h, w = cell_bgr.shape[:2]
    if h <= 10 or w <= 10:
        return cell_bgr
    my, mx = min(4, h // 6), min(4, w // 6)
    inner = cell_bgr[my : h - my, mx : w - mx].copy()
    ih, iw = inner.shape[:2]
    if ih < 4 or iw < 4:
        return None
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    bg = float(np.percentile(gray, 85))
    bg_u8 = int(round(min(255.0, max(200.0, bg))))
    line_thr = bg * 0.85

    for r in list(range(min(6, ih))) + list(range(max(0, ih - 6), ih)):
        if (gray[r] < line_thr).mean() > 0.48:
            inner[r, :] = bg_u8
    for c in list(range(min(6, iw))) + list(range(max(0, iw - 6), iw)):
        if (gray[:, c] < line_thr).mean() > 0.48:
            inner[:, c] = bg_u8

    gray2 = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    if (gray2 < min(175.0, bg * 0.72)).sum() < 4:
        return None
    return inner


def _tight_ink_crop(inner_bgr: np.ndarray, pad_y: int = 4, pad_x: int = 6) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2GRAY)
    bg = float(np.percentile(gray, 85))
    ys, xs = np.where(gray < min(175.0, bg * 0.72))
    if len(xs) == 0:
        return None
    h, w = inner_bgr.shape[:2]
    ix1 = max(0, int(xs.min()) - pad_x)
    iy1 = max(0, int(ys.min()) - pad_y)
    ix2 = min(w, int(xs.max()) + 1 + pad_x)
    iy2 = min(h, int(ys.max()) + 1 + pad_y)
    return inner_bgr[iy1:iy2, ix1:ix2]


def _has_stacked_fraction(inner_bgr: np.ndarray) -> bool:
    """Detect a stacked math fraction (numerator / horizontal vinculum / denominator) inside a table cell."""
    gray = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2GRAY)
    bg = float(np.percentile(gray, 85))
    ink = (gray < min(135.0, bg * 0.58)).astype(np.uint8)
    ys, xs = np.where(ink > 0)
    if len(ys) < 12:
        return False
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    ih, iw = y2 - y1, x2 - x1
    if ih < 26 or iw < 8:
        return False
    sub = ink[y1:y2, x1:x2]
    for r in range(int(ih * 0.25), int(ih * 0.75)):
        max_run, cur = 0, 0
        for v in sub[r]:
            if v:
                cur += 1
                if cur > max_run:
                    max_run = cur
            else:
                cur = 0
        if max_run >= max(8, int(0.45 * iw)):
            above = int(sub[: max(0, r - 1)].sum())
            below = int(sub[min(ih, r + 3) :].sum())
            if above >= 6 and below >= 6:
                r_top, r_bot = max(0, r - 4), min(ih, r + 5)
                min_a = int(sub[r_top:r].sum(axis=1).min()) if r > r_top else 99
                min_b = int(sub[r + 1 : r_bot].sum(axis=1).min()) if r + 1 < r_bot else 99
                if min_a <= 3 or min_b <= 3:
                    return True
    return False


def _has_dark_ink(crop_bgr: np.ndarray, min_pixels: int = 4) -> bool:
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 4 or crop_bgr.shape[1] < 4:
        return False
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    bg = float(np.percentile(gray, 85))
    return int((gray < min(175.0, bg * 0.72)).sum()) >= min_pixels


def _snap_formula_edges(
    crop_bgr: np.ndarray,
    fx1: int,
    fy1: int,
    fx2: int,
    fy2: int,
    det_boxes: List[Dict[str, Any]],
) -> Tuple[int, int, int, int]:
    """
    Refine inline_formula left/right edges so adjacent short text words (e.g. 'và') aren't clipped
    when a det_box starts inside the formula edge and extends cleanly outside it.
    """
    h, w = crop_bgr.shape[:2]
    fx1, fy1 = max(0, fx1), max(0, fy1)
    fx2, fy2 = min(w, fx2), min(h, fy2)
    if fx2 - fx1 < 8 or fy2 - fy1 < 6:
        return fx1, fy1, fx2, fy2

    band_gray = cv2.cvtColor(crop_bgr[fy1:fy2, :], cv2.COLOR_BGR2GRAY)
    col_dark = (band_gray < 165).sum(axis=0) > 0

    # If a det_box starts inside the right third of the formula and extends outside fx2, snap fx2 back to whitespace gap
    for b in det_boxes:
        bx1, by1, bx2, by2 = b["bbox"]
        if min(by2, fy2) - max(by1, fy1) < 6:
            continue
        if bx1 > fx1 + 0.45 * (fx2 - fx1) and bx1 < fx2 - 4 and bx2 >= fx2:
            s_lo = max(fx1 + 8, int(bx1) - 10)
            s_hi = min(fx2, int(bx1) + 18)
            gap_x = None
            run = 0
            best_run = 0
            for x in range(s_lo, s_hi):
                if not col_dark[x]:
                    run += 1
                    if run >= best_run:
                        best_run = run
                        gap_x = x - run // 2
                else:
                    run = 0
            if gap_x is not None and best_run >= 2:
                fx2 = gap_x
        if bx2 < fx2 - 0.45 * (fx2 - fx1) and bx2 > fx1 + 4 and bx1 <= fx1:
            s_lo = max(fx1, int(bx2) - 18)
            s_hi = min(fx2 - 8, int(bx2) + 10)
            gap_x = None
            run = 0
            best_run = 0
            for x in range(s_lo, s_hi):
                if not col_dark[x]:
                    run += 1
                    if run >= best_run:
                        best_run = run
                        gap_x = x - run // 2
                else:
                    run = 0
            if gap_x is not None and best_run >= 2:
                fx1 = gap_x

    # If edge still slices through ink (e.g. middle of 'cos'), step outward up to 22px to nearest whitespace gap
    if fx1 > 0 and col_dark[fx1]:
        for d in range(1, 22):
            if fx1 - d >= 0 and not col_dark[fx1 - d]:
                fx1 -= d
                break
    if fx2 < w and col_dark[min(w - 1, fx2 - 1)]:
        for d in range(1, 22):
            if fx2 + d < w and not col_dark[fx2 + d]:
                fx2 += d
                break
    return max(0, fx1), fy1, min(w, fx2), fy2


class FlashDocumentOCR:
    def __init__(
        self,
        flash_onnx: Path,
        flash_vocab: Path,
        doc_models_dir: Path = DOC_MODELS_DIR,
        use_beam_lm: bool = True,
        threads: int = 4,
        use_doc_ori: bool = True,
        use_uvdoc: bool = True,
        use_textline_ori: bool = True,
        use_inline_formula: bool = True,
    ):
        self.threads = threads
        self.use_beam_lm = use_beam_lm
        self.use_doc_ori = use_doc_ori
        self.use_uvdoc = use_uvdoc
        self.use_textline_ori = use_textline_ori
        self.use_inline_formula = use_inline_formula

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

        # Module 0A: doc_ori
        self.doc_ori_sess = None
        self.doc_ori_labels = ["0", "90", "180", "270"]
        doc_ori_path = doc_models_dir / "doc_ori/inference.onnx"
        if self.use_doc_ori and doc_ori_path.exists():
            self.doc_ori_sess = make_ort_session(doc_ori_path, threads)
            doc_ori_yml = doc_models_dir / "doc_ori/inference.yml"
            if doc_ori_yml.exists():
                with open(doc_ori_yml, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
                self.doc_ori_labels = [str(x) for x in cfg.get("PostProcess", {}).get("Topk", {}).get("label_list", self.doc_ori_labels)]

        # Module 0B: UVDoc
        self.uvdoc_sess = None
        uvdoc_path = doc_models_dir / "uvdoc/inference.onnx"
        if self.use_uvdoc and uvdoc_path.exists():
            self.uvdoc_sess = make_ort_session(uvdoc_path, threads)

        # Module 2B: textline_ori
        self.textline_ori_sess = None
        self.textline_ori_labels = ["0_degree", "180_degree"]
        tl_ori_path = doc_models_dir / "textline_ori/inference.onnx"
        if self.use_textline_ori and tl_ori_path.exists():
            self.textline_ori_sess = make_ort_session(tl_ori_path, threads)
            tl_ori_yml = doc_models_dir / "textline_ori/inference.yml"
            if tl_ori_yml.exists():
                with open(tl_ori_yml, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
                self.textline_ori_labels = [str(x) for x in cfg.get("PostProcess", {}).get("Topk", {}).get("label_list", self.textline_ori_labels)]

    def recognize_formula_inline(self, crop_bgr: np.ndarray) -> Tuple[str, str]:
        """Run pix2text-mfr on an inline formula crop, returning (clean_latex, trailing_punct)."""
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 6 or crop_bgr.shape[1] < 6:
            return "", ""
        mfr = run_pix2text_mfr(self.mfr_enc, self.mfr_dec, self.mfr_tok, crop_bgr)
        latex = clean_latex_str(mfr["latex"])
        trailing = ""
        if latex.endswith(",") or latex.endswith("."):
            trailing = latex[-1]
            latex = latex[:-1].strip()
        return latex, trailing

    def recognize_line(self, crop_bgr: np.ndarray) -> str:
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 6 or crop_bgr.shape[1] < 6:
            return ""
        # Module 2B: textline_ori (0 / 180 deg)
        if self.textline_ori_sess is not None and self.use_textline_ori:
            crop_bgr, _, _ = check_textline_orientation(self.textline_ori_sess, self.textline_ori_labels, crop_bgr, conf_thresh=0.85)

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

    def recognize_text_region(
        self,
        crop_bgr: np.ndarray,
        inline_formulas: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> List[str]:
        h, w = crop_bgr.shape[:2]
        active_formulas = inline_formulas if (self.use_inline_formula and inline_formulas) else []

        if h <= 52 and not active_formulas:
            txt = self.recognize_line(crop_bgr)
            return [txt] if txt else []

        boxes, _, _ = db_detect_lines(
            self.det_sess,
            crop_bgr,
            thresh=float(self.det_post.get("thresh", 0.25)),
            box_thresh=float(self.det_post.get("box_thresh", 0.45)),
            unclip_ratio=1.8,
        )

        if not active_formulas:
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

        # Module 4D: Inline Formula Merger (left-to-right text + $...$ per line)
        if not boxes:
            boxes = [{"bbox": [0, 0, w, h], "score": 1.0}]

        # 1. Snap formula edges against adjacent text det_boxes so neighboring words aren't clipped
        snapped_formulas = [_snap_formula_edges(crop_bgr, fx1, fy1, fx2, fy2, boxes) for (fx1, fy1, fx2, fy2) in active_formulas]

        # 2. Drop det_boxes that are mostly subsumed inside a formula box (e.g. fraction numerator/denominator)
        kept_boxes: List[Dict[str, Any]] = []
        for b in boxes:
            bx1, by1, bx2, by2 = b["bbox"]
            ba = max(1.0, float((bx2 - bx1) * (by2 - by1)))
            subsumed = False
            for fb in snapped_formulas:
                inter = _bbox_inter((bx1, by1, bx2, by2), fb)
                if inter / ba >= 0.60:
                    subsumed = True
                    break
            if not subsumed:
                kept_boxes.append(b)

        # 3. Group det_boxes and formulas into logical horizontal lines
        line_groups: List[Dict[str, Any]] = []

        def _vert_match(y1a: float, y2a: float, y1b: float, y2b: float) -> bool:
            cya, cyb = 0.5 * (y1a + y2a), 0.5 * (y1b + y2b)
            ha, hb = max(1.0, y2a - y1a), max(1.0, y2b - y1b)
            v_inter = max(0.0, min(y2a, y2b) - max(y1a, y1b))
            return abs(cya - cyb) <= max(14.0, 0.5 * min(ha, hb)) or (v_inter / min(ha, hb) >= 0.45)

        for b in sorted(kept_boxes, key=lambda x: 0.5 * (x["bbox"][1] + x["bbox"][3])):
            bx1, by1, bx2, by2 = b["bbox"]
            placed = False
            for grp in line_groups:
                if _vert_match(by1, by2, grp["y1"], grp["y2"]):
                    grp["boxes"].append(b)
                    grp["y1"] = min(grp["y1"], by1)
                    grp["y2"] = max(grp["y2"], by2)
                    placed = True
                    break
            if not placed:
                line_groups.append({"y1": float(by1), "y2": float(by2), "boxes": [b], "formulas": []})

        for fb in snapped_formulas:
            fx1, fy1, fx2, fy2 = fb
            best_grp = None
            best_dist = 1e9
            fcy = 0.5 * (fy1 + fy2)
            for grp in line_groups:
                gcy = 0.5 * (grp["y1"] + grp["y2"])
                v_inter = max(0.0, min(fy2, grp["y2"]) - max(fy1, grp["y1"]))
                if v_inter > 0 or abs(fcy - gcy) <= 22.0:
                    dist = abs(fcy - gcy)
                    if dist < best_dist:
                        best_dist = dist
                        best_grp = grp
            if best_grp is not None:
                best_grp["formulas"].append(fb)
            else:
                line_groups.append({"y1": float(fy1), "y2": float(fy2), "boxes": [], "formulas": [fb]})

        line_groups.sort(key=lambda g: g["y1"])

        out_lines: List[str] = []
        for grp in line_groups:
            g_formulas = sorted(grp["formulas"], key=lambda f: f[0])
            segments: List[Tuple[str, int, int, int, int]] = []  # ("text"|"formula", x1, y1, x2, y2)

            for fx1, fy1, fx2, fy2 in g_formulas:
                segments.append(("formula", fx1, fy1, fx2, fy2))

            for b in grp["boxes"]:
                bx1, by1, bx2, by2 = b["bbox"]
                # Subtract horizontal spans of formulas on this line
                spans: List[Tuple[int, int]] = [(bx1, bx2)]
                for fx1, _, fx2, _ in g_formulas:
                    next_spans: List[Tuple[int, int]] = []
                    for sx1, sx2 in spans:
                        if fx2 <= sx1 or fx1 >= sx2:
                            next_spans.append((sx1, sx2))
                        else:
                            if sx1 < fx1 - 2:
                                next_spans.append((sx1, fx1))
                            if fx2 + 2 < sx2:
                                next_spans.append((fx2, sx2))
                    spans = next_spans
                for sx1, sx2 in spans:
                    if sx2 - sx1 >= 10:
                        sub_check = crop_bgr[max(0, by1) : min(h, by2), max(0, sx1) : min(w, sx2)]
                        if _has_dark_ink(sub_check):
                            segments.append(("text", sx1, by1, sx2, by2))

            segments.sort(key=lambda s: s[1])
            rendered: List[Tuple[str, str, str]] = []  # (kind, content, trailing)
            for kind, sx1, sy1, sx2, sy2 in segments:
                if kind == "text":
                    sub = crop_bgr[max(0, sy1 - 3) : min(h, sy2 + 3), max(0, sx1 - 3) : min(w, sx2 + 3)]
                    txt = self.recognize_line(sub)
                    if txt:
                        rendered.append(("text", txt, ""))
                else:
                    sub = crop_bgr[max(0, sy1 - 2) : min(h, sy2 + 2), max(0, sx1 - 2) : min(w, sx2 + 2)]
                    latex, trailing = self.recognize_formula_inline(sub)
                    if latex:
                        rendered.append(("formula", f"${latex}$", trailing))
                    else:
                        txt = self.recognize_line(sub)
                        if txt:
                            rendered.append(("text", txt, ""))

            parts: List[str] = []
            for idx_r, (kind, content, trailing) in enumerate(rendered):
                if kind == "formula" and trailing:
                    nxt = rendered[idx_r + 1][1] if idx_r + 1 < len(rendered) else ""
                    if not nxt.lstrip().startswith(trailing):
                        parts.append(content + trailing)
                    else:
                        parts.append(content)
                else:
                    parts.append(content)

            if parts:
                joined = " ".join(parts)
                joined = re.sub(r"\s+([,.;:)!?])", r"\1", joined)
                joined = re.sub(r"([,;:])\1+", r"\1", joined)
                out_lines.append(joined.strip())

        return out_lines

    def recognize_table_markdown(
        self,
        crop_bgr: np.ndarray,
        table_origin_xy: Tuple[int, int] = (0, 0),
        inline_formulas: Optional[List[Tuple[float, float, float, float]]] = None,
    ) -> Tuple[str, str]:
        """Run SLANet_plus for cell structure, OCR each cell with Flash / MFR, return (md_table, plain_table)."""
        h, w = crop_bgr.shape[:2]
        ox, oy = table_origin_xy
        local_formulas = []
        if self.use_inline_formula and inline_formulas:
            for fx1, fy1, fx2, fy2 in inline_formulas:
                local_formulas.append((fx1 - ox, fy1 - oy, fx2 - ox, fy2 - oy))

        scale = 488.0 / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        pad = np.zeros((488, 488, 3), dtype=np.float32)
        pad[:nh, :nw] = (resized - IMAGENET_MEAN) / IMAGENET_STD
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

                cell_txt = ""
                if cell_crop.size > 0:
                    cleaned = _clean_table_cell_borders(cell_crop)
                    if cleaned is not None:
                        tight = _tight_ink_crop(cleaned, pad_y=4, pad_x=6)
                        use_mfr = False

                        if self.use_inline_formula:
                            cell_box = (float(x1), float(y1), float(x2), float(y2))
                            cell_area = max(1.0, _bbox_area(cell_box))
                            for fb in local_formulas:
                                inter = _bbox_inter(cell_box, fb)
                                f_area = max(1.0, _bbox_area(fb))
                                if inter / cell_area > 0.50 or (inter / f_area > 0.65 and _has_stacked_fraction(cleaned)):
                                    use_mfr = True
                                    break
                            if not use_mfr and _has_stacked_fraction(cleaned):
                                use_mfr = True

                        if use_mfr:
                            mfr_in = tight if tight is not None else cleaned
                            latex, _ = self.recognize_formula_inline(mfr_in)
                            if latex:
                                cell_txt = f"${latex}$"
                        if not cell_txt:
                            rec_crop = tight if tight is not None else cleaned
                            cell_lines = self.recognize_text_region(rec_crop)
                            cell_txt = " ".join(cell_lines).strip()

                cell_txt = cell_txt.replace("|", "\\|").strip()
                cur_row.append(cell_txt)

        if cur_row:
            rows.append(cur_row)

        if not rows:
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
        unwarp_mode: str = "auto",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        # Module 0A: Document Orientation (0 / 90 / 180 / 270)
        ori_angle, ori_conf = "0", 1.0
        work = img_bgr
        if self.doc_ori_sess is not None and self.use_doc_ori:
            work, ori_angle, ori_conf = run_doc_orientation(self.doc_ori_sess, self.doc_ori_labels, work, conf_thresh=0.75)

        # Module 0B (always): UVDoc before layout if --unwarp
        dewarped = False
        if unwarp_mode == "always" and self.uvdoc_sess is not None and self.use_uvdoc:
            work = run_uvdoc_dewarp(self.uvdoc_sess, work)
            dewarped = True

        img = enhance_document_image(work, enabled=enhance)
        h, w = img.shape[:2]

        # Module 1: Layout Analysis (run at 0.15 so table inline_formula candidates are available too)
        raw_layout = run_layout_v4(self.layout_sess, self.layout_labels, img, score_thresh=0.15)
        if unwarp_mode == "auto" and not dewarped and self.uvdoc_sess is not None and self.use_uvdoc:
            if should_auto_unwarp(raw_layout.get("deformation", []), ori_conf):
                work = run_uvdoc_dewarp(self.uvdoc_sess, work)
                img = enhance_document_image(work, enabled=enhance)
                h, w = img.shape[:2]
                raw_layout = run_layout_v4(self.layout_sess, self.layout_labels, img, score_thresh=0.15)
                dewarped = True

        all_regions = raw_layout["regions"]
        high_regions = [r for r in all_regions if r["score"] >= 0.40]
        regions = sort_regions_reading_order(high_regions, w)

        inline_text_formulas = dedup_inline_formulas(
            [r for r in all_regions if r["class"] == "inline_formula" and r["score"] >= 0.38]
        )
        inline_table_formulas = dedup_inline_formulas(
            [r for r in all_regions if r["class"] == "inline_formula" and r["score"] >= 0.15]
        )

        block_regions = [r for r in regions if r["class"] not in ("inline_formula", "header_image", "footer_image")]

        md_blocks: List[str] = []
        txt_blocks: List[str] = []
        fig_count = 0

        if not block_regions:
            local_fmls = [
                (int(round(f["bbox"][0])), int(round(f["bbox"][1])), int(round(f["bbox"][2])), int(round(f["bbox"][3])))
                for f in inline_text_formulas
            ]
            lines = self.recognize_text_region(img, inline_formulas=local_fmls)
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
                    tbl_box = (float(x1), float(y1), float(x2), float(y2))
                    tbl_fmls = []
                    for f in inline_table_formulas:
                        fb = tuple(f["bbox"])
                        if _bbox_inter(tbl_box, fb) / max(1.0, _bbox_area(fb)) >= 0.65:
                            tbl_fmls.append(fb)
                    md_tbl, txt_tbl = self.recognize_table_markdown(
                        crop,
                        table_origin_xy=(x1, y1),
                        inline_formulas=tbl_fmls,
                    )
                    if md_tbl:
                        md_blocks.append(md_tbl)
                        txt_blocks.append(txt_tbl)
                elif cls in ("image", "chart", "seal"):
                    fig_count += 1
                    fig_rel = f"assets/{page_name}_fig_{fig_count:02d}.png"
                    if assets_dir is not None:
                        assets_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(assets_dir / f"{page_name}_fig_{fig_count:02d}.png"), crop)
                    labels = self.recognize_text_region(crop)
                    cap = " | ".join(labels[:8]) if labels else f"Hình minh họa {fig_count}"
                    md_blocks.append(f"![{cap}]({fig_rel})")
                    if labels:
                        txt_blocks.append(f"[Hình {fig_count}: {cap}]")
                elif cls in ("number", "header", "footer"):
                    continue
                else:
                    reg_box = (float(x1), float(y1), float(x2), float(y2))
                    local_fmls: List[Tuple[int, int, int, int]] = []
                    if self.use_inline_formula:
                        for f in inline_text_formulas:
                            fb = tuple(f["bbox"])
                            if _bbox_inter(reg_box, fb) / max(1.0, _bbox_area(fb)) >= 0.55:
                                lfx1 = max(0, int(round(fb[0])) - x1)
                                lfy1 = max(0, int(round(fb[1])) - y1)
                                lfx2 = min(x2 - x1, int(round(fb[2])) - x1)
                                lfy2 = min(y2 - y1, int(round(fb[3])) - y1)
                                if lfx2 - lfx1 >= 6 and lfy2 - lfy1 >= 6:
                                    local_fmls.append((lfx1, lfy1, lfx2, lfy2))
                    lines = self.recognize_text_region(crop, inline_formulas=local_fmls)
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
            "num_inline_formulas": len(inline_text_formulas),
            "doc_ori_angle": ori_angle,
            "doc_ori_conf": round(ori_conf, 4),
            "dewarped": dewarped,
            "elapsed_ms": elapsed_ms,
        }


def main():
    parser = argparse.ArgumentParser(description="Flash OCR v4.2 Document OCR -> .md & .txt")
    parser.add_argument("--input", type=Path, required=True, help="Input image file or directory of images")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for .md, .txt, and assets/")
    parser.add_argument("--flash-onnx", type=Path, default=Path("05-models/flash_v4.2_int8.onnx"))
    parser.add_argument("--flash-vocab", type=Path, default=Path("05-models/flash_v4.2_vocab.txt"))
    parser.add_argument("--doc-models-dir", type=Path, default=DOC_MODELS_DIR)
    parser.add_argument("--no-beam", action="store_true")
    parser.add_argument("--no-enhance", action="store_true")
    parser.add_argument("--no-doc-ori", action="store_true", help="Disable Module 0A doc orientation")
    parser.add_argument("--unwarp", action="store_true", help="Always run Module 0B UVDoc dewarping")
    parser.add_argument("--auto-unwarp", dest="auto_unwarp", action="store_true", default=True, help="Auto-trigger UVDoc on curved/skewed pages (default)")
    parser.add_argument("--no-auto-unwarp", dest="auto_unwarp", action="store_false", help="Disable auto-unwarp")
    parser.add_argument("--no-unwarp", action="store_true", help="Disable Module 0B UVDoc completely")
    parser.add_argument("--no-textline-ori", action="store_true", help="Disable Module 2B textline orientation")
    parser.add_argument("--no-inline-formula", action="store_true", help="Disable Module 4D inline formula merger")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    if args.no_unwarp:
        unwarp_mode = "never"
    elif args.unwarp:
        unwarp_mode = "always"
    elif args.auto_unwarp:
        unwarp_mode = "auto"
    else:
        unwarp_mode = "never"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = args.out_dir / "assets"

    engine = FlashDocumentOCR(
        flash_onnx=args.flash_onnx,
        flash_vocab=args.flash_vocab,
        doc_models_dir=args.doc_models_dir,
        use_beam_lm=(not args.no_beam),
        threads=args.threads,
        use_doc_ori=(not args.no_doc_ori),
        use_uvdoc=(unwarp_mode != "never"),
        use_textline_ori=(not args.no_textline_ori),
        use_inline_formula=(not args.no_inline_formula),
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
        res = engine.process_page(
            img,
            p.stem,
            assets_dir=assets_dir,
            enhance=(not args.no_enhance),
            unwarp_mode=unwarp_mode,
        )
        (args.out_dir / f"{p.stem}.md").write_text(res["markdown"], encoding="utf-8")
        (args.out_dir / f"{p.stem}.txt").write_text(res["text"], encoding="utf-8")
        all_md.append(f"<!-- Page: {p.stem} -->\n\n{res['markdown']}")
        all_txt.append(f"=== {p.stem} ===\n{res['text']}")
        print(
            f"[OK] {p.name} -> {res['num_regions']} regions, {res['num_inline_formulas']} inline_fml, "
            f"{res['num_figures']} figs, ori={res['doc_ori_angle']}°({res['doc_ori_conf']}), "
            f"unwarp={res['dewarped']}, {res['elapsed_ms']} ms",
            flush=True,
        )

    if len(img_paths) > 1:
        (args.out_dir / "document.md").write_text("\n\n---\n\n".join(all_md), encoding="utf-8")
        (args.out_dir / "document.txt").write_text("\n\n".join(all_txt), encoding="utf-8")


if __name__ == "__main__":
    main()
