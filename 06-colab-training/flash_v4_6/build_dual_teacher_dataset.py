#!/usr/bin/env python3
"""
Chưng cất nhãn dòng sạch từ 2 Thầy lớn: LightOnOCR-3-4B (63 trang) + PaddleOCR-VL-1.8 (80 trang).
- Dùng det_v3.onnx cắt dòng thực tế trên ảnh trang SGK Toán 11 (giống hệt lúc web chạy!).
- So khớp mỗi crop với tập dòng sạch của LightOnOCR-3-4B (ưu tiên #1) và PaddleOCR-VL-1.8 (#2).
- Đặc biệt ưu tiên giữ các dòng mà Flash v4.5 đọc hơi lệch dấu/ký tự nhưng 2 Thầy lớn đồng thuận chuẩn xác
  -> tập Hard-Error Distillation siêu giá trị cho Flash v4.6!
"""

import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
for sub in ("flash_v4", "flash_v4_4"):
    p = REPO_ROOT / "06-colab-training" / sub
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dataset import Vocab
from preprocess_v44 import preprocess_line_v44, preprocess_page_v44

IMG_DIR = Path("/home/antigravity/flash_v4_train/data/toan11_png/input_toan11_all")
OUT_DIR = Path("/home/antigravity/flash_v4_train/dataset_v46")
CROPS_DIR = OUT_DIR / "dual_teacher_crops"


def strip_md_lines(text: str) -> List[str]:
    if not text:
        return []
    out = []
    for raw in text.splitlines():
        s = unicodedata.normalize("NFC", raw).strip()
        if not s or s.startswith("---") or s.startswith("```") or s.startswith("|---"):
            continue
        s = re.sub(r"^#{1,6}\s+", "", s)
        s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
        s = re.sub(r"\*(.+?)\*", r"\1", s)
        s = s.replace("$", "").replace("\\,", " ").replace("\\;", " ")
        s = re.sub(r"\s+", " ", s).strip()
        if 2 <= len(s) <= 96:
            out.append(s)
    return out


def main():
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    lighton_p = REPO_ROOT / "04-du-lieu/ocr-teachers-toan11-full/outputs/lightonocr_3_4b.jsonl"
    paddle_p = REPO_ROOT / "04-du-lieu/ocr-teachers-toan11-full/outputs/paddleocr_vl_1.8.jsonl"

    lo_map: Dict[str, List[str]] = {}
    for l in lighton_p.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if not r.get("error") and not r.get("has_cjk"):
            lo_map[r["image"]] = strip_md_lines(r.get("text", ""))

    pv_map: Dict[str, List[str]] = {}
    for l in paddle_p.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if not r.get("error") and not r.get("has_cjk"):
            pv_map[r["image"]] = strip_md_lines(r.get("text", ""))

    # Tránh rò rỉ dữ liệu với tập val_toan11.jsonl
    val_pages = set()
    val_p = Path("/home/antigravity/flash_v4_train/dataset/toan11/val_toan11.jsonl")
    if val_p.exists():
        for l in val_p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            im = Path(json.loads(l)["image"]).name
            m = re.match(r"(\d{4})", im)
            if m:
                val_pages.add(m.group(1) + ".png")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    det_sess = ort.InferenceSession(str(REPO_ROOT / "05-models/det_v3.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    rec_sess = ort.InferenceSession(str(REPO_ROOT / "05-models/flash_v4.5_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    vocab = Vocab(REPO_ROOT / "05-models/flash_v4.5_vocab.txt")
    vocab_set = set(vocab.tokens)

    all_pages = sorted(set(lo_map.keys()) | set(pv_map.keys()))
    manifest_rows = []
    n_hard_fix = 0
    n_consensus = 0

    for pg in all_pages:
        if pg in val_pages:
            continue
        im_path = IMG_DIR / pg
        if not im_path.exists():
            continue
        lo_lines = lo_map.get(pg, [])
        pv_lines = pv_map.get(pg, [])
        if not lo_lines and not pv_lines:
            continue

        bgr = cv2.imread(str(im_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = preprocess_page_v44(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        sc = min(1280 / max(h, w), 1.0)
        nw = max(32, int(round(w * sc / 32) * 32))
        nh = max(32, int(round(h * sc / 32) * 32))
        rs = cv2.resize(rgb, (nw, nh))
        x = (rs.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        prob = det_sess.run(None, {det_sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0]
        n, labels, stats, _ = cv2.connectedComponentsWithStats((prob > 0.3).astype(np.uint8), connectivity=8)

        boxes = []
        for i in range(1, n):
            bx, by, bw, bh, cnt = stats[i]
            if cnt < 10:
                continue
            if float(prob[by : by + bh, bx : bx + bw][labels[by : by + bh, bx : bx + bw] == i].mean()) < 0.45:
                continue
            d = cnt * 1.65 / max(4, 2 * (bw + bh))
            dx, dy = d * 1.15, min(d * 0.78, bh * 0.24)
            x0, y0 = max(0, int((bx - dx) * w / nw) - 3), max(0, int((by - dy) * h / nh) - 2)
            x1, y1 = min(w, int((bx + bw + dx) * w / nw) + 3), min(h, int((by + bh + dy) * h / nh) + 2)
            if x1 - x0 >= 12 and y1 - y0 >= 10:
                boxes.append((y0, x0, x1, y1))
        boxes.sort()

        for bi, (y0, x0, x1, y1) in enumerate(boxes):
            crop = rgb[y0:y1, x0:x1]
            chw = preprocess_line_v44(crop, img_h=48, max_w=1024, pad_multiple=4)
            logits = rec_sess.run(None, {rec_sess.get_inputs()[0].name: chw[None].astype(np.float32)})[0][:, 0, :]
            hyp = vocab.decode_ctc_greedy(logits.argmax(axis=-1).tolist()).strip()
            if len(hyp) < 3:
                continue

            # Tìm dòng khớp tốt nhất từ LightOnOCR-3-4B (ưu tiên #1) và PaddleOCR-VL-1.8 (#2)
            best_lo, r_lo = "", 0.0
            for cand in lo_lines:
                if abs(len(cand) - len(hyp)) > max(12, len(hyp) * 0.45):
                    continue
                r = difflib.SequenceMatcher(None, hyp.lower(), cand.lower()).ratio()
                if r > r_lo:
                    r_lo, best_lo = r, cand

            best_pv, r_pv = "", 0.0
            for cand in pv_lines:
                if abs(len(cand) - len(hyp)) > max(12, len(hyp) * 0.45):
                    continue
                r = difflib.SequenceMatcher(None, hyp.lower(), cand.lower()).ratio()
                if r > r_pv:
                    r_pv, best_pv = r, cand

            chosen = ""
            src_tag = ""
            if r_lo >= 0.72 and r_pv >= 0.72:
                # Cả 2 Thầy cùng bắt được -> kiểm tra đồng thuận, ưu tiên LightOnOCR-3-4B
                agree = difflib.SequenceMatcher(None, best_lo.lower(), best_pv.lower()).ratio()
                if agree >= 0.82:
                    chosen = best_lo
                    src_tag = "dual_teacher_consensus"
                    n_consensus += 1
            elif r_lo >= 0.82:
                chosen = best_lo
                src_tag = "lighton_3_4b"
            elif r_pv >= 0.84:
                chosen = best_pv
                src_tag = "paddleocr_vl_1.8"

            if not chosen:
                continue
            # Đảm bảo mọi ký tự nằm trong vocab Flash
            if sum(1 for c in chosen if c not in vocab_set) > 0:
                continue

            out_img = CROPS_DIR / f"{pg[:-4]}_b{bi:03d}.png"
            cv2.imwrite(str(out_img), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            is_fix = hyp != chosen
            if is_fix:
                n_hard_fix += 1
            manifest_rows.append({
                "image": str(out_img),
                "text": chosen,
                "w": int(crop.shape[1]),
                "h": int(crop.shape[0]),
                "source": src_tag,
                "hard_fix": is_fix,
            })

    out_m = OUT_DIR / "train_dual_teacher.jsonl"
    with out_m.open("w", encoding="utf-8") as f:
        for r in manifest_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[DUAL-TEACHER DISTILL] pages={len(all_pages)} (skip val={len(val_pages)}) | lines={len(manifest_rows):,} | consensus={n_consensus:,} | hard_fixes_vs_v45={n_hard_fix:,}", flush=True)


if __name__ == "__main__":
    main()
