#!/usr/bin/env python3
"""
Port 1:1 thuật toán `CleanColorTransform` từ mã nguồn mở OSS-DocumentScanner
(https://github.com/ossappscollective/OSS-DocumentScanner/blob/main/cpp/src/CleanColorTransform.cpp).
Đặc điểm vượt trội chuẩn phần mềm Scanner chuyên nghiệp:
1. Ước lượng trường màu nền giấy (PaperField) bằng trung bình phân vị 66%..91% từng ô lưới
   -> miễn nhiễm với cả nét chữ tối lẫn đốm lóa sáng; ô nào chứa ảnh/bàn tối được nội suy từ ô giấy gần nhất.
2. Tính mật độ vùng ảnh/đồ thị (density) để bảo vệ hình vẽ, bảng màu, bút dạ quang.
3. Dùng đường cong Hermite mượt (`ease`) trên cả độ lệch sáng (gap) lẫn độ lệch màu (chroma)
   -> khử sạch bóng râm/ngả vàng thành giấy trắng 255 mà KHÔNG làm đứt dấu thanh tiếng Việt hay bệt nét.
"""

import math
import cv2
import numpy as np


def _ease(lo: float, hi: float, val: np.ndarray) -> np.ndarray:
    t = np.clip((val - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def oss_clean_color(
    rgb: np.ndarray,
    white: float = 100.0,
    tol: float = 13.0,
    scale: float = 12.0,
    exposure: float = 82.0,
    color: float = 75.0,
    ink: float = 35.0,
    protect: float = 75.0,
) -> np.ndarray:
    """Chạy CleanColorTransform chuẩn OSS-DocumentScanner trên ảnh RGB uint8."""
    h, w = rgb.shape[:2]
    short_edge = min(h, w)
    step = max(16, int(round(short_edge * (scale / 100.0))))
    cols = max(2, int(math.ceil(w / step)) + 1)
    rows = max(2, int(math.ceil(h / step)) + 1)

    rgb_f = rgb.astype(np.float32)
    luma = 0.2126 * rgb_f[:, :, 0] + 0.7152 * rgb_f[:, :, 1] + 0.0722 * rgb_f[:, :, 2]

    # Tham chiếu trắng toàn trang (phân vị 92% độ sáng)
    white_ref = float(np.percentile(luma[::4, ::4], 92))
    white_ref = max(120.0, min(255.0, white_ref))

    # 1. Ước lượng PaperField theo phân vị 66%..91% mỗi ô lưới
    cell_color = np.zeros((rows, cols, 3), dtype=np.float32)
    valid = []
    missing = []
    rad = int(round(step * 0.65))
    hop = max(1, step // 10)

    for j in range(rows):
        y0 = min(h - 1, j * step)
        ya, yb = max(0, y0 - rad), min(h, y0 + rad + 1)
        for i in range(cols):
            x0 = min(w - 1, i * step)
            xa, xb = max(0, x0 - rad), min(w, x0 + rad + 1)
            patch_l = luma[ya:yb:hop, xa:xb:hop].reshape(-1)
            patch_c = rgb_f[ya:yb:hop, xa:xb:hop].reshape(-1, 3)
            if patch_l.size < 8:
                missing.append((j, i))
                continue
            order = np.argsort(patch_l)
            lo_idx = int(patch_l.size * 0.66)
            hi_idx = max(lo_idx + 1, int(math.ceil(patch_l.size * 0.91)))
            if float(patch_l[order[lo_idx]]) < white_ref * 0.64:
                missing.append((j, i))
                continue
            cell_color[j, i] = patch_c[order[lo_idx:hi_idx]].mean(axis=0)
            valid.append((j, i))

    if not valid:
        return rgb.copy()

    # Nội suy ô thiếu (vùng ảnh/mép bàn tối) từ ô giấy hợp lệ gần nhất
    valid_arr = np.array(valid, dtype=np.int32)
    for (j, i) in missing:
        d2 = (valid_arr[:, 0] - j) ** 2 + (valid_arr[:, 1] - i) ** 2
        best_j, best_i = valid_arr[int(np.argmin(d2))]
        cell_color[j, i] = cell_color[best_j, best_i]

    # 2. Ước lượng mật độ (density) để bảo vệ vùng hình ảnh / đồ thị
    cell_density = np.zeros((rows, cols), dtype=np.float32)
    sat_full = rgb_f.max(axis=2) - rgb_f.min(axis=2)
    for j in range(rows):
        y0 = min(h - 1, j * step)
        ya, yb = max(0, y0 - rad), min(h, y0 + rad + 1)
        for i in range(cols):
            x0 = min(w - 1, i * step)
            xa, xb = max(0, x0 - rad), min(w, x0 + rad + 1)
            bg_l = max(1.0, float(0.2126 * cell_color[j, i, 0] + 0.7152 * cell_color[j, i, 1] + 0.0722 * cell_color[j, i, 2]))
            pl = luma[ya:yb:hop, xa:xb:hop]
            ps = sat_full[ya:yb:hop, xa:xb:hop]
            cost = np.maximum(_ease(0.10, 0.30, 1.0 - pl / bg_l), _ease(13.0, 40.0, ps))
            cell_density[j, i] = float(_ease(0.21, 0.60, np.array([cost.mean()], dtype=np.float32))[0])

    # Nội suy song tuyến trường giấy và mật độ về kích thước toàn ảnh
    paper_color = cv2.resize(cell_color, (w, h), interpolation=cv2.INTER_LINEAR)
    density_map = cv2.resize(cell_density, (w, h), interpolation=cv2.INTER_LINEAR)

    # 3. CleanPaper (đúng công thức C++ CleanColorTransform)
    w_f = white / 100.0
    exp_f = exposure / 100.0
    col_f = color / 100.0
    ink_f = ink / 100.0
    prot_f = protect / 100.0
    tol_f = tol / 100.0

    bg = np.maximum(1.0, 0.2126 * paper_color[:, :, 0] + 0.7152 * paper_color[:, :, 1] + 0.0722 * paper_color[:, :, 2])
    ratio = luma / bg
    gap = np.maximum(0.0, 1.0 - ratio)
    chroma = np.maximum(
        np.abs((rgb_f[:, :, 0] - rgb_f[:, :, 1]) - (paper_color[:, :, 0] - paper_color[:, :, 1]) * ratio),
        np.abs((rgb_f[:, :, 2] - rgb_f[:, :, 1]) - (paper_color[:, :, 2] - paper_color[:, :, 1]) * ratio),
    )

    foreground = np.maximum(_ease(0.035, 0.12, gap), _ease(5.0, 16.0, chroma)) if prot_f > 0 else np.zeros_like(gap)
    protection = 1.0 - prot_f * density_map * foreground

    paper = protection * (1.0 - _ease(tol_f * 0.20, tol_f, gap)) * (1.0 - _ease(5.0, 18.0, chroma))
    correction = protection * (0.42 + 0.58 * paper)
    gain = 1.0 + exp_f * correction * (np.clip(white_ref / bg, 0.82, 1.70) - 1.0)
    print_dark = 1.0 - ink_f * 0.35 * protection * (1.0 - paper) * (1.0 - _ease(12.0, 42.0, chroma)) * _ease(0.12, 0.65, gap)

    corrected = (rgb_f + col_f * correction[:, :, None] * (bg[:, :, None] - paper_color) * ratio[:, :, None]) * gain[:, :, None] * print_dark[:, :, None]
    wp = (w_f * paper)[:, :, None]
    result = corrected * (1.0 - wp) + 255.0 * wp
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)
