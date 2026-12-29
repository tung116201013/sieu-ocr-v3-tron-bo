#!/usr/bin/env python3
"""
Tiền xử lý ảnh chuẩn Flash OCR v4.4 (đồng bộ 1:1 giữa Python và Web JS):
1. Ảnh chụp điện thoại (nền tối/lệch sáng):
   - Ước lượng nền 2D (area 1/20 + dilate 3x3) & chia nền mượt.
   - Tự phát hiện vở ô ly / dòng kẻ ngang (1D sliding-max L=23 + erode vuông góc 3px).
   - Khử lưới theo từng kênh RGB (xóa cả ô ly xám/xanh lẫn đường kẻ lề đỏ),
     xóa chấm giao điểm 1px cô lập, tăng độ đậm nét bút bằng Gamma 2.4 và nối nét mềm 2x2.
2. Ảnh PDF / scan nền sáng:
   - Xóa mềm watermark xám nhạt theo độ bão hòa màu (giữ nguyên chữ màu, công thức và dấu thanh mảnh).
3. Tiền xử lý mức dòng (`preprocess_line_v44`):
   - Cắt lề trắng thừa ngang, tăng nét mảnh cho chữ viết tay siêu mảnh, thu về H=48 bằng INTER_AREA.
"""

import math
from typing import Tuple

import cv2
import numpy as np


def _remove_isolated_1px_dots(rgb: np.ndarray, dot_thresh: int = 225, bg_thresh: int = 238) -> np.ndarray:
    """Loại bỏ chấm giao điểm lưới ô ly 1x1 cô lập (không chạm dấu câu/chấm chữ i >= 2px)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dark = (gray < dot_thresh).astype(np.uint8)
    # Đếm số pixel tối trong lân cận 3x3 (bao gồm chính nó)
    nb = cv2.boxFilter(dark, ddepth=cv2.CV_16U, ksize=(3, 3), normalize=False)
    # Chấm 1px cô lập: chỉ có 1 hoặc 2 pixel tối trong 3x3 VÀ xung quanh 5x5 hầu như trắng
    nb5 = cv2.boxFilter((gray < bg_thresh).astype(np.uint8), ddepth=cv2.CV_16U, ksize=(5, 5), normalize=False)
    iso = (dark == 1) & (nb <= 2) & (nb5 <= 3)
    if iso.any():
        out = rgb.copy()
        out[iso] = 255
        return out
    return rgb


def preprocess_page_v44(rgb: np.ndarray, return_meta: bool = False):
    """Tiền xử lý cấp trang đồng bộ với Web JS v4.4."""
    h, w = rgb.shape[:2]
    gray_q = (
        rgb[::4, ::4, 0].astype(np.int32) * 77
        + rgb[::4, ::4, 1].astype(np.int32) * 150
        + rgb[::4, ::4, 2].astype(np.int32) * 29
    ) >> 8
    p50, p90 = np.percentile(gray_q, [50, 90])
    if (p50 < 115) and (p90 < 200):
        # Ảnh bảng xanh / bảng đen phấn trắng: đảo màu về nền sáng chữ tối rồi khử bóng 2D
        work = 255 - rgb
        bw, bh = max(14, round(w / 20)), max(14, round(h / 20))
        sm = cv2.resize(work, (bw, bh), interpolation=cv2.INTER_AREA)
        sm = cv2.dilate(sm, np.ones((3, 3), np.uint8))
        bg = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        norm = np.clip(work.astype(np.float32) * 252.0 / np.maximum(bg, 65.0), 0, 255)
        lum = norm[:, :, 0] * 0.299 + norm[:, :, 1] * 0.587 + norm[:, :, 2] * 0.114
        out_u8 = np.where(lum[:, :, None] >= 225.0, 255.0, np.clip((norm - 25.0) * (255.0 / 200.0), 0, 255)).astype(np.uint8)
        meta = {"mode": "dark_board_inv", "p50": float(p50), "p90": float(p90)}
        return (out_u8, meta) if return_meta else out_u8

    uneven = (p90 < 228) or (p90 - p50 > 22)

    if uneven:
        bw, bh = max(14, round(w / 20)), max(14, round(h / 20))
        sm = cv2.resize(rgb, (bw, bh), interpolation=cv2.INTER_AREA)
        sm = cv2.dilate(sm, np.ones((3, 3), np.uint8))
        bg = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        norm = np.clip(rgb.astype(np.float32) * 252.0 / np.maximum(bg, 65.0), 0, 255).astype(np.uint8)

        lum = cv2.cvtColor(norm, cv2.COLOR_RGB2GRAY)
        kh = cv2.getStructuringElement(cv2.MORPH_RECT, (23, 1))
        kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 23))
        bg_h = cv2.erode(cv2.dilate(lum, kh), np.ones((3, 1), np.uint8))
        bg_v = cv2.erode(cv2.dilate(lum, kv), np.ones((1, 3), np.uint8))
        gb = np.minimum(bg_h, bg_v)
        grid_frac = float(((gb >= 145) & (gb <= 235)).mean())
        has_grid = grid_frac >= 0.025

        if has_grid:
            out = norm.astype(np.float32)
            for c in range(3):
                ch = norm[:, :, c]
                bh_c = cv2.erode(cv2.dilate(ch, kh), np.ones((3, 1), np.uint8))
                bv_c = cv2.erode(cv2.dilate(ch, kv), np.ones((1, 3), np.uint8))
                gb_c = np.maximum(np.minimum(bh_c, bv_c).astype(np.float32), 145.0)
                out[:, :, c] = np.clip(out[:, :, c] * 255.0 / gb_c, 0, 255)

            lum2 = out[:, :, 0] * 0.299 + out[:, :, 1] * 0.587 + out[:, :, 2] * 0.114
            out = np.where(lum2[:, :, None] >= 226.0, 255.0, np.clip(out * (255.0 / 226.0), 0, 255))
            # Gamma 2.4 làm đậm nét bút bi mảnh về màu mực chuẩn (~40-90) trong khi giữ nền trắng 255
            out = 255.0 * np.power(out / 255.0, 2.4)
            out_u8 = np.clip(out, 0, 255).astype(np.uint8)
            out_u8 = _remove_isolated_1px_dots(out_u8)
            # Nối nét mềm 2x2 (45%) bù đứt nét 1px tại giao điểm đường kẻ ô ly
            er = cv2.erode(out_u8, np.ones((2, 2), np.uint8))
            out_u8 = np.clip(out_u8.astype(np.float32) * 0.55 + er.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)
            meta = {"mode": "photo_grid", "grid_frac": round(grid_frac, 4), "p50": float(p50), "p90": float(p90)}
            return (out_u8, meta) if return_meta else out_u8

        out_u8 = np.clip((norm.astype(np.float32) - 18.0) * (255.0 / 204.0), 0, 255).astype(np.uint8)
        meta = {"mode": "photo_plain", "grid_frac": round(grid_frac, 4), "p50": float(p50), "p90": float(p90)}
        return (out_u8, meta) if return_meta else out_u8

    # Ảnh PDF / scan sáng: xóa mềm watermark xám nhạt dựa theo độ bão hòa (saturation)
    mx = rgb.max(axis=2).astype(np.float32)
    mn = rgb.min(axis=2).astype(np.float32)
    sat = mx - mn
    lum = rgb[:, :, 0].astype(np.float32) * 0.299 + rgb[:, :, 1].astype(np.float32) * 0.587 + rgb[:, :, 2].astype(np.float32) * 0.114
    w_mask = np.clip((lum - 195.0) / 30.0, 0.0, 1.0) * np.clip((26.0 - sat) / 14.0, 0.0, 1.0)
    out = rgb.astype(np.float32) * (1.0 - w_mask[:, :, None]) + 255.0 * w_mask[:, :, None]
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    meta = {"mode": "bright_pdf", "p50": float(p50), "p90": float(p90)}
    return (out_u8, meta) if return_meta else out_u8


def preprocess_line_v44(
    img_rgb: np.ndarray,
    img_h: int = 48,
    max_w: int = 896,
    pad_multiple: int = 4,
    enhance_thin_strokes: bool = True,
) -> np.ndarray:
    """Tiền xử lý cấp dòng đồng bộ 1:1 giữa train/eval Python và Web JS."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # 1. Cắt lề trắng thừa 2 đầu ngang
    ink_mask = gray < 225
    col_has_ink = ink_mask.any(axis=0)
    if col_has_ink.any():
        xs = np.where(col_has_ink)[0]
        x1 = max(0, int(xs[0]) - 6)
        x2 = min(img_rgb.shape[1], int(xs[-1]) + 7)
        if x2 - x1 >= 12:
            img_rgb = img_rgb[:, x1:x2]
            gray = gray[:, x1:x2]

    # 2. Tăng đậm nét mảnh chỉ khi nét chữ quá mảnh (vd viết tay VNOnDB / bút bi mảnh)
    if enhance_thin_strokes:
        ink_pct = float((gray < 190).mean() * 100.0)
        if 0.3 < ink_pct < 4.5:
            eroded = cv2.erode(img_rgb, np.ones((2, 2), np.uint8), iterations=1)
            img_rgb = cv2.addWeighted(img_rgb, 0.40, eroded, 0.60, 0)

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
