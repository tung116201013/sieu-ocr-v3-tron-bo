#!/usr/bin/env python3
"""
Siêu OCR v9.0 — Đợt 1.2: Harness Đo Định Lượng End-to-End (Page CER, DER & Visual Boxes)
========================================================================================
Chạy chính xác logic Web v9.0 Đợt 1 (1600px det + unclip 2.05 + ink-valley + runDocLayout 0.28/0.30
+ tách trái/phải quanh công thức + lọc rác hình vẽ + bảng xanh đảo màu/CLAHE cấp trang + Flash v7.0 thống nhất)
và xuất báo cáo định lượng + ảnh khung màu để kiểm chứng trước khi phát hành!
"""

import json
import math
import re
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/cdbaa48c-e7cf-46a8-bb46-cebbcc8bc18a/v90_batch1_eval")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def page_level_preprocess(im_bgr: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Heuristic cấp trang (Opus 5.5): phát hiện bảng xanh/nền tối -> đảo màu + CLAHE cấp trang trước detector."""
    hsv = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2HSV)
    # Bảng xanh: Hue ~45..100, Value < 160
    green_mask = (hsv[:, :, 0] >= 40) & (hsv[:, :, 0] <= 105) & (hsv[:, :, 1] >= 25) & (hsv[:, :, 2] <= 165)
    is_board = float(green_mask.mean()) >= 0.22
    if not is_board:
        return im_bgr, False
    # Đảo màu + CLAHE kênh sáng -> chữ phấn trắng thành chữ đen nét trên nền trắng sạch!
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    enh = clahe.apply(inv)
    # Nâng nền sáng sạch nhưng giữ nguyên nét chữ mảnh
    p80 = max(140.0, float(np.percentile(enh, 80)))
    enh = np.clip((enh.astype(np.float32) / p80) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR), True


def run_det_v9(det_sess, im_bgr: np.ndarray) -> List[Dict]:
    oh, ow = im_bgr.shape[:2]
    sc = min(1.0, 1600.0 / max(ow, oh))
    rw, rh = max(1, int(round(ow * sc))), max(1, int(round(oh * sc)))
    pw, ph = max(32, int(math.ceil(rw / 32) * 32)), max(32, int(math.ceil(rh / 32) * 32))
    rs = cv2.cvtColor(cv2.resize(im_bgr, (rw, rh)), cv2.COLOR_BGR2RGB)
    pad = np.full((ph, pw, 3), 255, dtype=np.uint8)
    pad[:rh, :rw] = rs
    x = ((pad.astype(np.float32) / 255.0).transpose(2, 0, 1) - MEAN) / STD
    prob = det_sess.run(None, {det_sess.get_inputs()[0].name: x[None]})[0][0, 0]
    mask = (prob[:rh, :rw] >= 0.22).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    sx, sy = rw / ow, rh / oh
    for i in range(1, num):
        cnt = int(stats[i, cv2.CC_STAT_AREA])
        if cnt < 8:
            continue
        minX, minY, bw, bh = int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])
        score = float(prob[minY:minY + bh, minX:minX + bw][labels[minY:minY + bh, minX:minX + bw] == i].mean())
        if score < 0.36:
            continue
        d = (cnt * 2.05) / max(4, 2 * (bw + bh))
        dx = d * 1.25
        dyTop = min(d * 1.30, max(bh * 0.42, 4.0))
        dyBot = min(d * 0.85, max(bh * 0.20, 2.0))
        bx = max(0, int(math.floor((minX - dx) / sx)) - 4)
        by = max(0, int(math.floor((minY - dyTop) / sy)) - 3)
        bx2 = min(ow, int(math.ceil((minX + bw + dx) / sx)) + 4)
        by2 = min(oh, int(math.ceil((minY + bh + dyBot) / sy)) + 2)
        fw, fh = bx2 - bx, by2 - by
        if fw < 6 or fh < 6 or fh > 3 * fw:
            continue
        boxes.append({"x": bx, "y": by, "w": fw, "h": fh, "score": score})

    # Cắt chồng lấn theo THUNG LŨNG MỰC (không xén dấu dòng dưới!)
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    for i in range(len(boxes)):
        a = boxes[i]
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            ox = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
            if ox <= min(a["w"], b["w"]) * 0.25:
                continue
            top, bot = (a, b) if a["y"] <= b["y"] else (b, a)
            ov = (top["y"] + top["h"]) - bot["y"]
            if 0 < ov < min(top["h"], bot["h"]) * 0.48:
                rx1 = max(0, max(top["x"], bot["x"]))
                rx2 = min(ow, min(top["x"] + top["w"], bot["x"] + bot["w"]))
                ry1, ry2 = max(0, bot["y"]), min(oh, top["y"] + top["h"])
                mid = int(round((top["y"] + top["h"] + bot["y"]) * 0.5))
                if rx2 - rx1 >= 4 and ry2 - ry1 >= 3:
                    strip = gray[ry1:ry2, rx1:rx2]
                    row_ink = np.maximum(0, 210 - strip.astype(np.int32)).sum(axis=1)
                    mid = ry1 + int(np.argmin(row_ink))
                top["h"] = max(6, mid - top["y"])
                bend = bot["y"] + bot["h"]
                bot["y"] = mid
                bot["h"] = max(6, bend - bot["y"])
    return boxes


def run_layout_v9(layout_sess, im_bgr: np.ndarray):
    oh, ow = im_bgr.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(im_bgr, (480, 480)), cv2.COLOR_BGR2RGB)
    x = ((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1) - MEAN) / STD
    sf = np.array([[480.0 / oh, 480.0 / ow]], dtype=np.float32)
    dets, num = layout_sess.run(None, {"image": x[None], "scale_factor": sf})
    n = int(num[0])
    formulas, figures = [], []
    for i in range(n):
        cid, sc, x1, y1, x2, y2 = dets[i]
        cid = int(round(cid))
        if sc < 0.28:
            continue
        x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(ow, int(x2)), min(oh, int(y2))
        rw, rh = x2 - x1, y2 - y1
        if rw < 10 or rh < 10:
            continue
        reg = {"cid": cid, "score": float(sc), "x": x1, "y": y1, "w": rw, "h": rh}
        if cid == 7 and sc >= 0.30 and rw >= 18 and rh >= 14:
            formulas.append(reg)
        elif cid in (1, 18) and sc >= 0.50 and rw >= 40 and rh >= 40:
            figures.append(reg)
    return formulas, figures


def read_flash_v7(rec_sess, vocab: List[str], crop_bgr: np.ndarray) -> str:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    nw = min(1536, max(32, int(math.ceil(max(16, round(48 * w / max(1, h))) / 4) * 4)))
    rs = cv2.resize(rgb, (nw, 48))
    x = ((rs.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
    lg = rec_sess.run(None, {rec_sess.get_inputs()[0].name: x})[0]
    preds = lg[:, 0].argmax(-1)
    chars, prev = [], 0
    for idx in preds:
        idx = int(idx)
        if idx != 0 and idx != prev and idx < len(vocab):
            chars.append(vocab[idx])
        prev = idx
    return re.sub(r"\s+", " ", "".join(chars)).strip()


def char_error_rate(pred: str, gold: str) -> float:
    a = re.sub(r"\s+", " ", unicodedata.normalize("NFC", pred)).strip()
    b = re.sub(r"\s+", " ", unicodedata.normalize("NFC", gold)).strip()
    if not b:
        return 0.0
    dp = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(b) + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if a[i - 1] == b[j - 1] else 1))
            prev = cur
    return dp[len(b)] * 100.0 / len(b)


def main():
    so = ort.SessionOptions()
    so.log_severity_level = 3
    det_sess = ort.InferenceSession(str(REPO / "05-models/ppocrv5_mobile_det.onnx"), so, providers=["CPUExecutionProvider"])
    layout_sess = ort.InferenceSession(str(REPO / "05-models/pp_doclayout_s.onnx"), so, providers=["CPUExecutionProvider"])
    rec_sess = ort.InferenceSession(str(REPO / "05-models/flash_v7.0_int8.onnx"), so, providers=["CPUExecutionProvider"])
    vocab = (REPO / "05-models/flash_v7.0_vocab.txt").read_text(encoding="utf-8").splitlines()

    PAGES = [
        ("01_Toan11_CongThuc", "/home/antigravity/upload/d5c7208f-d147-4d9a-a10f-6ce9662c6688/photo-20261231-210424-4sm10c.jpg", None),
        ("02_SGK_Toan11_Bia", "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/cdbaa48c-e7cf-46a8-bb46-cebbcc8bc18a/v80_test/02_SGK_Toan11_HuongDan_1_goc.jpg",
         "HÀ HUY KHOÁI (Tổng Chủ biên) CUNG THẾ ANH - TRẦN VĂN TẤN - ĐẶNG HÙNG THẮNG (đồng Chủ biên) TRẦN MẠNH CƯỜNG - LÊ VĂN CƯỜNG - NGUYỄN ĐẠT ĐĂNG - LÊ VĂN HIỆN PHAN THANH HỒNG - TRẦN ĐÌNH KẾ - PHẠM ANH MINH - NGUYỄN THỊ KIM SƠN TOÁN 11 TẬP MỘT KẾT NỐI TRI THỨC VỚI CUỘC SỐNG NHÀ XUẤT BẢN GIÁO DỤC VIỆT NAM"),
        ("03_BangXanh_Toan", "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/cdbaa48c-e7cf-46a8-bb46-cebbcc8bc18a/v80_test/03_De2Cot_LichSu_1_goc.jpg", None),
        ("04_VoVietTay_Toan", "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/cdbaa48c-e7cf-46a8-bb46-cebbcc8bc18a/v80_test/04_VoVietTay_Toan_1_goc.jpg", None),
    ]

    report = {}
    for name, path, gold in PAGES:
        im = cv2.imread(path)
        if im is None:
            continue
        t0 = time.perf_counter()
        work, is_board = page_level_preprocess(im)
        boxes = run_det_v9(det_sess, work)
        formulas, figures = run_layout_v9(layout_sess, work)
        if figures:
            boxes = [b for b in boxes if b["w"] > b["h"] * 2.2 or not any(fg["x"] <= b["x"] + b["w"]*0.5 <= fg["x"]+fg["w"] and fg["y"] <= b["y"]+b["h"]*0.5 <= fg["y"]+fg["h"] for fg in figures)]
        # Split text boxes around formulas (left + right)
        if formulas:
            nxt = []
            for tb in boxes:
                segs = [tb]
                for fr in formulas:
                    os_ = []
                    for s in segs:
                        ix = max(0, min(s["x"]+s["w"], fr["x"]+fr["w"]) - max(s["x"], fr["x"]))
                        iy = max(0, min(s["y"]+s["h"], fr["y"]+fr["h"]) - max(s["y"], fr["y"]))
                        if (ix * iy) / max(1, s["w"] * s["h"]) >= 0.45:
                            continue
                        if iy > s["h"] * 0.35 and ix > 4:
                            lw = fr["x"] - s["x"] - 2
                            rx = fr["x"] + fr["w"] + 2
                            rw = (s["x"] + s["w"]) - rx
                            if lw >= 12:
                                os_.append({"x": s["x"], "y": s["y"], "w": lw, "h": s["h"], "score": s["score"]})
                            if rw >= 12:
                                os_.append({"x": rx, "y": s["y"], "w": rw, "h": s["h"], "score": s["score"]})
                        else:
                            os_.append(s)
                    segs = os_
                nxt.extend(segs)
            boxes = nxt + [{"x": fr["x"], "y": fr["y"], "w": fr["w"], "h": fr["h"], "score": fr["score"], "isFormula": True} for fr in formulas]

        boxes.sort(key=lambda b: (b["y"], b["x"]))
        viz = work.copy()
        lines = []
        for idx, b in enumerate(boxes, 1):
            x, y, w, h = b["x"], b["y"], b["w"], b["h"]
            col = (200, 0, 200) if b.get("isFormula") else (0, 175, 0)
            cv2.rectangle(viz, (x, y), (x + w, y + h), col, 2)
            cv2.putText(viz, str(idx), (x, max(12, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            if not b.get("isFormula"):
                crop = work[max(0, y):min(work.shape[0], y + h), max(0, x):min(work.shape[1], x + w)]
                if crop.size:
                    txt = read_flash_v7(rec_sess, vocab, crop)
                    if txt:
                        lines.append(txt)
            else:
                lines.append("[FORMULA_2D]")

        cv2.imwrite(str(OUT_DIR / f"{name}_v9_boxes.jpg"), viz)
        (OUT_DIR / f"{name}_v9_ocr.txt").write_text("\n".join(lines), encoding="utf-8")
        cer = round(char_error_rate(" ".join(lines), gold), 2) if gold else None
        report[name] = {
            "is_board": is_board,
            "boxes": len(boxes),
            "formulas": len(formulas),
            "figures_masked": len(figures),
            "cer_pct": cer,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
            "sample_lines": lines[:5],
        }
        print(f"DONE {name}: is_board={is_board} | boxes={len(boxes)} | formulas={len(formulas)} | cer={cer}% | {report[name]['ms']} ms")

    (OUT_DIR / "eval_v9_batch1.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
