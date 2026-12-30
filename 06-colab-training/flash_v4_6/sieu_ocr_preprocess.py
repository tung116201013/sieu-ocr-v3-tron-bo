#!/usr/bin/env python3
"""
Siêu OCR — Bộ tiền xử lý, cắt dòng & nhận diện công thức 2D (LaTeX) hoàn chỉnh (v1.0).

Quy trình chuẩn (KHÔNG nắn/biến dạng ảnh, giữ 100% độ nét gốc):
  1. load_bgr_exif()           : Tự xoay theo EXIF ảnh điện thoại.
  2. auto_orient_doc()         : Tự xoay góc vuông 0°/90°/180°/270° (doc_ori.onnx, 6.78 MB).
  3. camscanner_pro_v3()       : Tự nhận diện bảng xanh (HSV + Top-Hat) hoặc giấy/vở/đề/TV
                                 (khử nền 3 kênh độc lập hết ám xanh, xóa dòng kẻ mờ, đậm mực).
  4. detect_formulas_mfd()     : Phát hiện vùng công thức 2D / phân số (pix2text_mfd_int8.onnx).
  5. detect_text_boxes()       : Phát hiện dòng chữ xoay nghiêng (PP-OCRv5_det, lọc rìa đen).
  6. fuse_text_and_formulas()  : Hợp nhất chữ (xanh) + công thức 2D nguyên khối (tím) & tách cột.
  7. crop_rotated_line() + trim_crop_valley_strict(): Cắt xoay thẳng & gọt khe trắng chống dính dòng.
  8. recognize_formula_mfr()   : Đọc công thức 2D → LaTeX (pix2text_mfr INT8).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

DEFAULT_MODELS_DIR = str(Path(__file__).resolve().parents[2] / "05-models")


def load_bgr_exif(path: str, max_side: int = 1800) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    scale = min(1.0, max_side / float(max(w, h)))
    if scale < 1.0:
        im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def detect_green_board_mask(bgr: np.ndarray) -> np.ndarray:
    """Phát hiện vùng bảng xanh lá (phân biệt chuẩn bảng xanh 17-60% vs giấy/TV slide 0-3.7%)."""
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = (
        (h >= 50) & (h <= 95) & (s >= 28) & (v >= 20) & (v <= 155)
        & ((g - r) >= 10) & ((g - b) >= -6)
    )
    m_u8 = mask.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k)
    return m_u8 > 0


def is_blackboard(bgr: np.ndarray) -> tuple[bool, np.ndarray]:
    board_mask = detect_green_board_mask(bgr)
    if float(np.mean(board_mask)) >= 0.12:
        hsv_v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
        med_v = float(np.median(hsv_v[board_mask]))
        # True green chalkboard is dark (median V < 115); light-tinted paper & TV slides are brighter!
        if med_v < 115.0:
            return True, board_mask
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    p50 = float(np.percentile(gray, 50))
    p85 = float(np.percentile(gray, 85))
    p95 = float(np.percentile(gray, 95))
    if p50 < 80.0 and p85 < 120.0 and p95 < 195.0:
        return True, np.ones(gray.shape, dtype=bool)
    return False, board_mask


def process_blackboard_tophat(bgr: np.ndarray, board_mask: np.ndarray) -> np.ndarray:
    """Biến chữ phấn trắng trên bảng xanh/đen thành chữ đen đậm trên nền trắng tinh."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    bg = cv2.morphologyEx(gray, cv2.MORPH_OPEN, k)
    tophat = cv2.subtract(gray, bg)

    if board_mask is not None and float(np.mean(board_mask)) >= 0.08:
        board_vals = tophat[board_mask]
        p995 = max(20.0, float(np.percentile(board_vals, 99.6)))
        noise_floor = min(0.28, max(0.10, float(np.percentile(board_vals, 72)) / p995))
    else:
        p995 = max(25.0, float(np.percentile(tophat, 99.6)))
        noise_floor = 0.13

    norm = np.clip(tophat.astype(np.float32) / p995, 0.0, 1.0)
    norm = np.clip((norm - noise_floor) / max(0.1, 1.0 - noise_floor), 0.0, 1.0)
    chalk = np.power(norm, 0.65)
    inv = np.clip((1.0 - chalk) * 255.0, 0, 255).astype(np.uint8)
    er = cv2.erode(inv, np.ones((2, 2), np.uint8))
    inv = cv2.addWeighted(inv, 0.68, er, 0.32, 0)
    blur = cv2.GaussianBlur(inv, (0, 0), 1.0)
    inv = cv2.addWeighted(inv, 1.50, blur, -0.50, 0)
    return cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)


def remove_faint_ruled_lines(norm_bgr: np.ndarray) -> np.ndarray:
    """Nâng nhẹ dòng kẻ ngang mờ của vở ô ly mà không làm mất gạch phân số hay viền bảng đậm."""
    gray = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (85, 1))
    horiz_dark = cv2.morphologyEx(inv, cv2.MORPH_OPEN, h_kernel)
    mask_faint = (horiz_dark >= 10) & (horiz_dark <= 95) & (inv <= horiz_dark + 22)
    if float(np.mean(mask_faint)) < 0.004:
        return norm_bgr
    mask_u8 = cv2.dilate(mask_faint.astype(np.uint8) * 255, np.ones((3, 1), np.uint8))
    final_mask = (mask_u8 > 0) & (~(inv > 105))
    out = norm_bgr.copy()
    out[final_mask] = np.clip(out[final_mask].astype(np.int32) + 45, 0, 255).astype(np.uint8)
    return out


def camscanner_pro_v3(bgr: np.ndarray) -> tuple[np.ndarray, str, bool, np.ndarray]:
    """Tiền xử lý CamScanner Pro v3 (giấy/vở/đề/TV) hoặc Top-Hat (bảng xanh)."""
    is_bb, board_mask = is_blackboard(bgr)
    if is_bb:
        return process_blackboard_tophat(bgr, board_mask), "Blackboard-TopHat", True, board_mask

    h, w = bgr.shape[:2]
    sw, sh = max(32, w // 4), max(32, h // 4)
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bg_channels = []
    for c in range(3):
        ch = cv2.dilate(small[:, :, c], k_dil)
        ch = cv2.medianBlur(ch, 15)
        ch = cv2.GaussianBlur(ch, (0, 0), 3.0)
        bg_channels.append(cv2.resize(ch, (w, h), interpolation=cv2.INTER_LINEAR))
    bg = np.maximum(cv2.merge(bg_channels).astype(np.float32), 25.0)
    norm = np.clip((bgr.astype(np.float32) / bg) * 255.0, 0, 255).astype(np.uint8)
    norm = remove_faint_ruled_lines(norm)

    hsv = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    gray_bgr = cv2.cvtColor(cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    alpha = np.clip((sat.astype(np.float32) - 18.0) / 22.0, 0.0, 1.0)[:, :, None]
    hsv_boost = hsv.copy()
    hsv_boost[:, :, 1] = np.clip(sat.astype(np.float32) * 1.25, 0, 255).astype(np.uint8)
    vivid_bgr = cv2.cvtColor(hsv_boost, cv2.COLOR_HSV2BGR)
    clean = vivid_bgr.astype(np.float32) * alpha + gray_bgr.astype(np.float32) * (1.0 - alpha)

    t = np.clip((clean - 42.0) / (226.0 - 42.0), 0.0, 1.0)
    out = np.clip(np.power(t, 2.35) * 255.0, 0, 255).astype(np.uint8)
    er = cv2.erode(out, np.ones((2, 2), np.uint8))
    out = cv2.addWeighted(out, 0.70, er, 0.30, 0)
    blur = cv2.GaussianBlur(out, (0, 0), 1.05)
    out = cv2.addWeighted(out, 1.55, blur, -0.55, 0)
    return out, "CamScanner-v3", False, board_mask


def merge_horizontal_fragments(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gộp các mảnh ký tự nhỏ nằm sát cùng dòng (max_gap <= 0.45*h), không gộp xuyên cột/gáy sách."""
    if not boxes:
        return boxes
    boxes = sorted(boxes, key=lambda b: (b["cy"], b["cx"]))
    changed = True
    while changed:
        changed = False
        used = [False] * len(boxes)
        out = []
        for i in range(len(boxes)):
            if used[i]:
                continue
            a = dict(boxes[i])
            used[i] = True
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                b = boxes[j]
                if abs(a["ang"] - b["ang"]) > 12.0:
                    continue
                ay0, ay1 = a["cy"] - a["h"] / 2, a["cy"] + a["h"] / 2
                by0, by1 = b["cy"] - b["h"] / 2, b["cy"] + b["h"] / 2
                ov_y = max(0.0, min(ay1, by1) - max(ay0, by0))
                if ov_y / max(1.0, min(a["h"], b["h"])) < 0.50:
                    continue
                ax0, ax1 = a["cx"] - a["w"] / 2, a["cx"] + a["w"] / 2
                bx0, bx1 = b["cx"] - b["w"] / 2, b["cx"] + b["w"] / 2
                gap = max(bx0 - ax1, ax0 - bx1)
                if min(a["w"], b["w"]) >= max(a["h"], b["h"]) * 1.35:
                    continue
                if gap <= max(a["h"], b["h"]) * 0.45:
                    nx0, nx1 = min(ax0, bx0), max(ax1, bx1)
                    ny0, ny1 = min(ay0, by0), max(ay1, by1)
                    a = {
                        "cx": (nx0 + nx1) / 2.0,
                        "cy": (ny0 + ny1) / 2.0,
                        "w": nx1 - nx0,
                        "h": ny1 - ny0,
                        "ang": a["ang"] if a["w"] >= b["w"] else b["ang"],
                        "score": max(a["score"], b["score"]),
                        "type": a.get("type", "text"),
                    }
                    used[j] = True
                    changed = True
            out.append(a)
        boxes = out
    return boxes


def sort_reading_order_columns(boxes: list[dict[str, Any]], img_w: int) -> list[dict[str, Any]]:
    """Sắp xếp thứ tự đọc có tự động tách cột (trái → phải, trên → dưới)."""
    if len(boxes) <= 2:
        return sorted(boxes, key=lambda b: (b["cy"], b["cx"]))
    xs0 = [b["cx"] - b["w"] / 2 for b in boxes]
    xs1 = [b["cx"] + b["w"] / 2 for b in boxes]
    gx0, gx1 = min(xs0), max(xs1)
    span = gx1 - gx0
    if span > img_w * 0.45 and len(boxes) >= 8:
        best_x, best_cross = None, 9999
        for frac in np.linspace(0.28, 0.72, 23):
            sx = gx0 + span * frac
            left = [b for b in boxes if b["cx"] + b["w"] / 2 <= sx + 12]
            right = [b for b in boxes if b["cx"] - b["w"] / 2 >= sx - 12]
            cross = len(boxes) - len(left) - len(right)
            if len(left) >= 4 and len(right) >= 4 and cross <= max(2, int(len(boxes) * 0.08)):
                if cross < best_cross:
                    best_cross = cross
                    best_x = sx
        if best_x is not None:
            left = [b for b in boxes if b["cx"] + b["w"] / 2 <= best_x + 12]
            right = [b for b in boxes if b["cx"] - b["w"] / 2 >= best_x - 12]
            mid = [b for b in boxes if b not in left and b not in right]
            min_y = min(x["cy"] for x in left + right)
            top_mid = [b for b in mid if b["cy"] < min_y + 20]
            bot_mid = [b for b in mid if b not in top_mid]
            return (
                sort_reading_order_columns(top_mid, img_w)
                + sort_reading_order_columns(left, img_w)
                + sort_reading_order_columns(right, img_w)
                + sort_reading_order_columns(bot_mid, img_w)
            )
    med_h = float(np.median([b["h"] for b in boxes]))
    row_tol = max(10.0, med_h * 0.48)
    boxes = sorted(boxes, key=lambda b: b["cy"])
    rows = [[boxes[0]]]
    for b in boxes[1:]:
        row_cy = float(np.mean([x["cy"] for x in rows[-1]]))
        if abs(b["cy"] - row_cy) <= row_tol:
            rows[-1].append(b)
        else:
            rows.append([b])
    out = []
    for r in rows:
        r.sort(key=lambda b: b["cx"])
        out.extend(r)
    return out


def crop_rotated_line(bgr: np.ndarray, box: dict[str, Any]) -> np.ndarray:
    cx, cy, bw, bh, ang = box["cx"], box["cy"], box["w"], box["h"], box["ang"]
    ih, iw = bgr.shape[:2]
    rad = int(np.hypot(bw, bh) * 0.65) + 4
    x0, y0 = max(0, int(cx) - rad), max(0, int(cy) - rad)
    x1, y1 = min(iw, int(cx) + rad), min(ih, int(cy) + rad)
    sub = bgr[y0:y1, x0:x1]
    if sub.size == 0:
        return np.full((48, 48, 3), 255, dtype=np.uint8)
    M_sub = cv2.getRotationMatrix2D((cx - x0, cy - y0), ang, 1.0)
    rot = cv2.warpAffine(sub, M_sub, (sub.shape[1], sub.shape[0]),
                         flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    rx0 = max(0, int(round((cx - x0) - bw / 2)))
    ry0 = max(0, int(round((cy - y0) - bh / 2)))
    rx1 = min(rot.shape[1], int(round((cx - x0) + bw / 2)))
    ry1 = min(rot.shape[0], int(round((cy - y0) + bh / 2)))
    crop = rot[ry0:ry1, rx0:rx1]
    return crop if crop.size > 0 else np.full((48, 48, 3), 255, dtype=np.uint8)


def trim_crop_valley_strict(crop: np.ndarray) -> np.ndarray:
    """Gọt khe trắng và mảnh chân chữ dòng trên/dưới sau khi đã cắt xoay thẳng."""
    if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    ink = (gray < 200).astype(np.uint8)
    h, w = ink.shape
    row_cnt = ink.sum(axis=1)
    top_cut, bot_cut = 0, h
    for y in range(int(h * 0.36), 0, -1):
        if row_cnt[y] <= max(1, int(w * 0.008)) and row_cnt[:y].sum() > 0 and y <= int(h * 0.34):
            top_cut = y + 1
            break
    for y in range(int(h * 0.64), h - 1):
        if row_cnt[y] <= max(1, int(w * 0.008)) and row_cnt[y + 1:].sum() > 0 and (h - y) <= int(h * 0.34):
            bot_cut = y
            break
    sub = crop[top_cut:bot_cut, :]
    sub_ink = ink[top_cut:bot_cut, :]
    rows = np.where(sub_ink.any(axis=1))[0]
    cols = np.where(sub_ink.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return crop
    return sub[max(0, int(rows[0]) - 2):min(sub.shape[0], int(rows[-1]) + 3),
               max(0, int(cols[0]) - 4):min(sub.shape[1], int(cols[-1]) + 5)]


class SieuOCRPreprocessor:
    """Trọn bộ tiền xử lý + xoay thẳng + cắt dòng PP-OCRv5 + Công thức 2D LaTeX."""

    def __init__(
        self,
        models_dir: str = DEFAULT_MODELS_DIR,
        det_model_path: str | None = None,
        enable_ori: bool = True,
        enable_formula: bool = True,
    ):
        self.models_dir = models_dir
        prov = ["CPUExecutionProvider"]

        # 1. Auto 0/90/180/270 orientation
        ori_p = os.path.join(models_dir, "doc_ori.onnx")
        self.ori_sess = ort.InferenceSession(ori_p, providers=prov) if (enable_ori and os.path.exists(ori_p)) else None

        # 2. Text line detector (PP-OCRv5)
        if det_model_path is None:
            for cand in ["ppocrv5_server_det.onnx", "ppocrv5_mobile_det.onnx", "det_v3.onnx"]:
                p = os.path.join(models_dir, cand)
                if os.path.exists(p):
                    det_model_path = p
                    break
        self.det_sess = ort.InferenceSession(det_model_path, providers=prov) if det_model_path else None

        # 3. Formula detector & LaTeX recognizer (Pix2Text MFD + MFR INT8)
        mfd_p = os.path.join(models_dir, "pix2text_mfd_int8.onnx")
        enc_p = os.path.join(models_dir, "pix2text_mfr_encoder_int8.onnx")
        dec_p = os.path.join(models_dir, "pix2text_mfr_decoder_int8.onnx")
        tok_p = os.path.join(models_dir, "pix2text_mfr_tokenizer.json")
        gen_p = os.path.join(models_dir, "pix2text_mfr_gen_config.json")
        self.mfd_sess = ort.InferenceSession(mfd_p, providers=prov) if (enable_formula and os.path.exists(mfd_p)) else None
        self.enc_sess = ort.InferenceSession(enc_p, providers=prov) if (enable_formula and os.path.exists(enc_p)) else None
        self.dec_sess = ort.InferenceSession(dec_p, providers=prov) if (enable_formula and os.path.exists(dec_p)) else None
        self.id2tok: dict[int, str] = {}
        self.gen_cfg: dict[str, Any] = {}
        if os.path.exists(tok_p):
            with open(tok_p, encoding="utf-8") as fp:
                vocab = json.load(fp)["model"]["vocab"]
            self.id2tok = {v: k for k, v in vocab.items()} if isinstance(vocab, dict) else {i: v[0] for i, v in enumerate(vocab)}
        if os.path.exists(gen_p):
            with open(gen_p, encoding="utf-8") as fp:
                self.gen_cfg = json.load(fp)

    def auto_orient_doc(self, bgr: np.ndarray) -> tuple[np.ndarray, int]:
        if self.ori_sess is None:
            return bgr, 0
        img = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = ((rgb - mean) / std).transpose(2, 0, 1)[None]
        probs = self.ori_sess.run(None, {self.ori_sess.get_inputs()[0].name: inp})[0][0]
        cls = int(np.argmax(probs))
        conf = float(probs[cls])
        angles = [0, 90, 180, 270]
        ang = angles[cls]
        if conf < 0.70 or ang == 0:
            return bgr, 0
        if ang == 90:
            return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE), 90
        if ang == 180:
            return cv2.rotate(bgr, cv2.ROTATE_180), 180
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE), 270

    def detect_formulas_mfd(self, proc_bgr: np.ndarray, conf_thr: float = 0.52) -> list[dict[str, Any]]:
        if self.mfd_sess is None:
            return []
        h, w = proc_bgr.shape[:2]
        sz = 768
        r = min(sz / h, sz / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (sz - nw) // 2, (sz - nh) // 2
        pad = np.full((sz, sz, 3), 114, dtype=np.uint8)
        pad[dh:dh + nh, dw:dw + nw] = cv2.resize(proc_bgr, (nw, nh))
        inp = (cv2.cvtColor(pad, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.mfd_sess.run(None, {self.mfd_sess.get_inputs()[0].name: inp})[0][0]
        if out.shape[0] < out.shape[1]:
            out = out.T
        scores = out[:, 4:].max(axis=1)
        keep = scores >= conf_thr
        bxywh, sc = out[keep, :4], scores[keep]
        if len(bxywh) == 0:
            return []
        x0 = (bxywh[:, 0] - bxywh[:, 2] / 2 - dw) / r
        y0 = (bxywh[:, 1] - bxywh[:, 3] / 2 - dh) / r
        bw, bh = bxywh[:, 2] / r, bxywh[:, 3] / r
        idxs = cv2.dnn.NMSBoxes(
            [[float(a), float(b), float(c), float(d)] for a, b, c, d in zip(x0, y0, bw, bh)],
            [float(s) for s in sc], conf_thr, 0.45,
        )
        gray = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2GRAY)
        res = []
        for i in (idxs.flatten() if len(idxs) else []):
            ax0, ay0 = max(0, int(x0[i])), max(0, int(y0[i]))
            ax1, ay1 = min(w, int(x0[i] + bw[i])), min(h, int(y0[i] + bh[i]))
            if (ax1 - ax0) < 42 or (ay1 - ay0) < 26:
                continue
            if (ax0 + ax1) / 2 < w * 0.10 or (ax0 + ax1) / 2 > w * 0.90:
                if float(np.median(gray[ay0:ay1, ax0:ax1])) < 100.0:
                    continue
            roi_ink = (gray[ay0:ay1, ax0:ax1] < 200).astype(np.uint8)
            rh, rw = ay1 - ay0, ax1 - ax0
            rcnt = roi_ink.sum(axis=1)
            for y in range(int(rh * 0.45), 2, -1):
                if rcnt[y] <= max(1, int(rw * 0.01)) and rcnt[:y].sum() > 0:
                    ay0 = ay0 + y + 1
                    break
            res.append({
                "cx": (ax0 + ax1) / 2.0, "cy": (ay0 + ay1) / 2.0,
                "w": float(ax1 - ax0), "h": float(ay1 - ay0),
                "ang": 0.0, "score": float(sc[i]), "type": "formula",
            })
        return res

    def detect_text_boxes(
        self, proc_bgr: np.ndarray, is_bb: bool = False, board_mask: np.ndarray | None = None,
        max_side: int = 1280, thresh: float = 0.22, box_thresh: float = 0.36, unclip_ratio: float = 1.38,
    ) -> list[dict[str, Any]]:
        if self.det_sess is None:
            return []
        h, w = proc_bgr.shape[:2]
        scale = min(1.0, max_side / float(max(h, w)))
        nh = max(32, int(round(h * scale / 32.0)) * 32)
        nw = max(32, int(round(w * scale / 32.0)) * 32)
        resized = cv2.resize(proc_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = ((rgb - mean) / std).transpose(2, 0, 1)[None]
        prob = self.det_sess.run(None, {self.det_sess.get_inputs()[0].name: inp})[0][0, 0]
        bitmap = (prob >= thresh).astype(np.uint8)
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        gray_full = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2GRAY)

        bb_keep = None
        if is_bb and board_mask is not None and float(np.mean(board_mask)) >= 0.08:
            k_exp = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35))
            bb_keep = cv2.dilate(board_mask.astype(np.uint8) * 255, k_exp) > 0

        sx, sy = w / float(nw), h / float(nh)
        boxes = []
        for cnt in contours:
            if cv2.contourArea(cnt) < 4:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(mask, [cnt - [x, y]], -1, 1, -1)
            score = float(prob[y:y + bh, x:x + bw][mask == 1].mean()) if np.any(mask == 1) else 0.0
            if score < box_thresh:
                continue
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (rw, rh), ang = rect
            if rw < rh:
                rw, rh = rh, rw
                ang -= 90.0
            if ang < -45.0:
                ang += 90.0
            elif ang > 45.0:
                ang -= 90.0
            area = rw * rh
            perim = 2.0 * (rw + rh) + 1e-5
            dist = area * unclip_ratio / perim
            ew = (rw + 2.0 * dist * 1.06) * sx
            eh = (rh + 2.0 * dist * 0.85) * sy
            ecx, ecy = cx * sx, cy * sy
            if ew < 8 or eh < 8:
                continue
            if bb_keep is not None:
                ix, iy = int(np.clip(round(ecx), 0, w - 1)), int(np.clip(round(ecy), 0, h - 1))
                if not bb_keep[iy, ix]:
                    continue
            elif ecx < w * 0.12 or ecx > w * 0.88:
                rx0, rx1 = max(0, int(ecx - ew / 2)), min(w, int(ecx + ew / 2))
                ry0, ry1 = max(0, int(ecy - eh / 2)), min(h, int(ecy + eh / 2))
                if rx1 > rx0 and ry1 > ry0 and float(np.median(gray_full[ry0:ry1, rx0:rx1])) < 100.0:
                    continue
            boxes.append({"cx": ecx, "cy": ecy, "w": ew, "h": eh, "ang": ang, "score": score, "type": "text"})
        return merge_horizontal_fragments(boxes)

    def recognize_formula_mfr(self, crop_bgr: np.ndarray, max_len: int = 80) -> str:
        if self.enc_sess is None or self.dec_sess is None:
            return ""
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        s = min(384.0 / w, 384.0 / h)
        nw, nh = max(1, int(w * s)), max(1, int(h * s))
        res = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
        can = np.full((384, 384, 3), 255, dtype=np.uint8)
        y0, x0 = (384 - nh) // 2, (384 - nw) // 2
        can[y0:y0 + nh, x0:x0 + nw] = res
        inp = ((can.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        enc_out = self.enc_sess.run(None, {self.enc_sess.get_inputs()[0].name: inp})[0]
        bos = int(self.gen_cfg.get("decoder_start_token_id", 2))
        eos = int(self.gen_cfg.get("eos_token_id", 2))
        ids = [bos]
        dec_in = [i.name for i in self.dec_sess.get_inputs()]
        for _ in range(max_len):
            logits = self.dec_sess.run(None, {dec_in[0]: np.array([ids], dtype=np.int64), dec_in[1]: enc_out})[0]
            nxt = int(np.argmax(logits[0, -1]))
            if nxt == eos:
                break
            ids.append(nxt)
        return "".join(self.id2tok.get(i, "") for i in ids[1:]).replace("Ġ", " ").replace("▁", " ").strip()

    def process_image(self, image_path: str, max_side: int = 1800, recognize_formulas: bool = True) -> dict[str, Any]:
        orig = load_bgr_exif(image_path, max_side=max_side)
        rot_img, rot_ang = self.auto_orient_doc(orig)
        proc, mode, is_bb, board_mask = camscanner_pro_v3(rot_img)
        fboxes = [] if is_bb else self.detect_formulas_mfd(proc)
        tboxes = self.detect_text_boxes(proc, is_bb=is_bb, board_mask=board_mask)

        # Fuse: replace shattered text fragments inside 2D formula boxes
        kept_text = []
        for tb in tboxes:
            tx0, tx1 = tb["cx"] - tb["w"] / 2, tb["cx"] + tb["w"] / 2
            ty0, ty1 = tb["cy"] - tb["h"] / 2, tb["cy"] + tb["h"] / 2
            t_area = max(1.0, (tx1 - tx0) * (ty1 - ty0))
            inside = False
            for fb in fboxes:
                fx0, fx1 = fb["cx"] - fb["w"] / 2, fb["cx"] + fb["w"] / 2
                fy0, fy1 = fb["cy"] - fb["h"] / 2, fb["cy"] + fb["h"] / 2
                if (max(0.0, min(tx1, fx1) - max(tx0, fx0)) * max(0.0, min(ty1, fy1) - max(ty0, fy0))) / t_area >= 0.45:
                    inside = True
                    break
            if not inside:
                kept_text.append(tb)

        boxes = sort_reading_order_columns(kept_text + fboxes, proc.shape[1])
        items = []
        for b in boxes:
            crop = crop_rotated_line(proc, b)
            if b["type"] != "formula":
                crop = trim_crop_valley_strict(crop)
                latex = ""
            else:
                latex = self.recognize_formula_mfr(crop) if recognize_formulas else ""
            items.append({"box": b, "crop": crop, "type": b["type"], "latex": latex})
        return {"mode": mode, "rotated": rot_ang, "processed": proc, "items": items}


def main():
    ap = argparse.ArgumentParser(description="Siêu OCR — Tiền xử lý, cắt dòng & công thức 2D hoàn chỉnh")
    ap.add_argument("image", help="Đường dẫn ảnh đầu vào")
    ap.add_argument("--out-dir", default="sieu_ocr_out", help="Thư mục lưu ảnh kết quả")
    ap.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    ap.add_argument("--no-formula", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    pipe = SieuOCRPreprocessor(models_dir=args.models_dir, enable_formula=not args.no_formula)
    res = pipe.process_image(args.image)
    cv2.imwrite(os.path.join(args.out_dir, "processed.jpg"), res["processed"])
    vis = res["processed"].copy()
    for idx, it in enumerate(res["items"], 1):
        b = it["box"]
        pts = cv2.boxPoints(((b["cx"], b["cy"]), (b["w"], b["h"]), b["ang"])).astype(np.int32)
        col = (220, 40, 220) if it["type"] == "formula" else (40, 195, 40)
        cv2.polylines(vis, [pts], True, col, 3 if it["type"] == "formula" else 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(args.out_dir, f"crop_{idx:03d}_{it['type']}.png"), it["crop"])
        if it["latex"]:
            print(f"[#{idx:02d} FORMULA] {it['latex']}")
    cv2.imwrite(os.path.join(args.out_dir, "boxes.jpg"), vis)
    print(f"Done: mode={res['mode']} rot={res['rotated']}° items={len(res['items'])} -> {args.out_dir}")


if __name__ == "__main__":
    main()
