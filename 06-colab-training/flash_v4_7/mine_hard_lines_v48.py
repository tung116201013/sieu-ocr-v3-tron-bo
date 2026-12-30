#!/usr/bin/env python3
"""
Khai thác dữ liệu dòng KHÓ (Chữ viết tay + Bảng xanh + Đề cương) cho Flash v4.8:
- Dùng đúng pipeline chuẩn 1:1 với web: doc_ori.onnx + CamScanner Pro v3 / Blackboard Top-Hat
  + PP-OCRv5_server_det.onnx + Pix2Text MFD (tách công thức 2D).
- Chấm độ tự tin (mean softmax prob) của Flash v4.7 INT8 + tỷ lệ âm tiết tiếng Việt trên từng dòng.
- Lưu song song:
  1) proc_crops/: ảnh dòng đã qua tiền xử lý (dùng để TRAIN Flash 1:1 với web).
  2) color_crops/: ảnh dòng màu tự nhiên đã xoay thẳng (dùng để cho 2 Thầy lớn VLM đọc TRỰC TIẾP từng dòng,
     triệt tiêu 100% lỗi ghép dòng full-page theo đúng khuyến nghị Helium QA!).
"""
import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
for sub in ("flash_v4", "flash_v4_4", "flash_v4_6"):
    p = str(REPO_ROOT / "06-colab-training" / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset import Vocab
from preprocess_v44 import preprocess_line_v44
from sieu_ocr_preprocess import (
    SieuOCRPreprocessor,
    camscanner_pro_v3,
    crop_rotated_line,
    load_bgr_exif,
    trim_crop_valley_strict,
)

BASE_DIR = Path("/home/antigravity/flash_v4_train/v48_hard_dataset")


def load_vi_dict():
    p = REPO_ROOT / "04-du-lieu/am_tiet_vi.txt"
    return {unicodedata.normalize("NFC", l.strip().lower()) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


def vi_syllable_ratio(text: str, vi_dict: set) -> float:
    toks = re.findall(r"[A-Za-zÀ-ỹ]+", text)
    if not toks:
        return 0.0
    hits = sum(1 for t in toks if t.lower() in vi_dict)
    return hits / len(toks)


def decode_with_conf(logits: np.ndarray, vocab: Vocab):
    # logits: (T, C)
    mx = logits.max(axis=-1, keepdims=True)
    ex = np.exp(logits - mx)
    probs = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-9)
    ids = logits.argmax(axis=-1).tolist()
    txt = vocab.decode_ctc_greedy(ids).strip()
    non_blank_probs = [float(probs[t, idx]) for t, idx in enumerate(ids) if idx != 0]
    conf = float(np.mean(non_blank_probs)) if non_blank_probs else 0.0
    return txt, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=50)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    raw_dir = BASE_DIR / "raw_photos"
    proc_dir = BASE_DIR / "proc_crops"
    color_dir = BASE_DIR / "color_crops"
    form_dir = BASE_DIR / "formula_crops"
    for d in (proc_dir, color_dir, form_dir):
        d.mkdir(parents=True, exist_ok=True)

    sel = json.loads((BASE_DIR / "selected_200.json").read_text(encoding="utf-8"))
    chunk = sel[args.start : args.end]
    vi_dict = load_vi_dict()

    det_server = Path("/home/antigravity/flash_v4_train/det_v5_test/ppocrv5_server_det.onnx")
    det_path = str(det_server) if det_server.exists() else str(REPO_ROOT / "05-models/ppocrv5_mobile_det.onnx")
    prep = SieuOCRPreprocessor(
        models_dir=str(REPO_ROOT / "05-models"),
        det_model_path=det_path,
        enable_ori=True,
        enable_formula=True,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    rec_sess = ort.InferenceSession(str(REPO_ROOT / "05-models/flash_v4.7_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    rec_in = rec_sess.get_inputs()[0].name
    vocab = Vocab(REPO_ROOT / "05-models/flash_v4.7_vocab.txt")

    records = []
    n_hard = 0
    n_easy = 0
    n_form = 0
    t0 = time.time()

    for idx, meta in enumerate(chunk, args.start + 1):
        fname = meta.get("local_fname", "")
        im_p = raw_dir / fname
        if not fname or not im_p.exists():
            continue

        orig = load_bgr_exif(str(im_p), max_side=1800)
        if orig is None:
            continue
        rot_bgr, rot_ang = prep.auto_orient_doc(orig)
        proc_bgr, mode_name, is_bb, board_mask = camscanner_pro_v3(rot_bgr)
        ih_p, iw_p = proc_bgr.shape[:2]

        fboxes = [] if is_bb else prep.detect_formulas_mfd(proc_bgr, conf_thr=0.52)
        tboxes = prep.detect_text_boxes(proc_bgr, is_bb=is_bb, board_mask=board_mask)

        # Lưu công thức 2D riêng
        for fi, fb in enumerate(fboxes):
            fc = crop_rotated_line(proc_bgr, fb)
            if fc.shape[0] >= 20 and fc.shape[1] >= 20:
                cv2.imwrite(str(form_dir / f"p{idx:03d}_f{fi:02d}.png"), fc)
                n_form += 1

        # Lọc box text nằm trong công thức 2D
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

        for bi, box in enumerate(kept_text):
            bx0, bx1 = float(box["cx"] - box["w"] / 2.0), float(box["cx"] + box["w"] / 2.0)
            if bx0 <= 8 or bx1 >= iw_p - 8:
                continue

            proc_crop = trim_crop_valley_strict(crop_rotated_line(proc_bgr, box))
            ch, cw = proc_crop.shape[:2]
            if ch < 16 or ch > 160 or cw < 44:
                continue
            aspect = cw / max(ch, 1)
            if aspect < 1.6 or aspect > 18.0:
                continue

            gray = cv2.cvtColor(proc_crop, cv2.COLOR_BGR2GRAY)
            ink = (gray < 180).astype(np.float32)
            ink_ratio = float(ink.mean())
            if ink_ratio < 0.025 or ink_ratio > 0.56:
                continue
            lr_ink = max(float(ink[:, :2].mean()), float(ink[:, -2:].mean()))
            if lr_ink > 0.16:
                continue

            # Cắt song song ảnh màu gốc có padding nhẹ (cho VLM đọc trực tiếp từng dòng siêu chuẩn)
            box_pad = dict(box)
            box_pad["w"] = box["w"] + 10
            box_pad["h"] = box["h"] + 8
            color_crop = crop_rotated_line(rot_bgr, box_pad)

            chw = preprocess_line_v44(cv2.cvtColor(proc_crop, cv2.COLOR_BGR2RGB), img_h=48, max_w=1024, pad_multiple=4)
            logits = rec_sess.run(None, {rec_in: chw[None].astype(np.float32)})[0][:, 0, :]
            hyp, conf = decode_with_conf(logits, vocab)
            if len(hyp) < 4:
                continue

            vi_r = vi_syllable_ratio(hyp, vi_dict)
            cat = meta.get("category", "")
            # Phân loại dòng KHÓ ưu tiên đưa 2 Thầy lớn đọc trực tiếp:
            # - Thuộc Vở ghi chép / Bảng xanh, HOẶC Flash v4.7 kém tự tin (< 0.91), HOẶC sai từ điển (< 0.90)
            is_hard = (cat in ("Vở ghi chép", "Bảng")) or (conf < 0.91) or (vi_r < 0.90)
            if is_hard:
                n_hard += 1
            else:
                n_easy += 1

            cid = f"p{idx:03d}_b{bi:03d}.png"
            proc_p = proc_dir / cid
            color_p = color_dir / cid
            cv2.imwrite(str(proc_p), proc_crop)
            cv2.imwrite(str(color_p), color_crop)

            records.append({
                "id": cid,
                "proc_image": str(proc_p),
                "color_image": str(color_p),
                "page": fname,
                "subject": meta.get("subject", ""),
                "category": cat,
                "mode": mode_name,
                "flash_v47": hyp,
                "conf": round(conf, 4),
                "vi_ratio": round(vi_r, 3),
                "is_hard": is_hard,
                "w": int(cw),
                "h": int(ch),
            })

        if (idx - args.start) % 10 == 0 or idx == args.start + len(chunk):
            print(f"[Mine v4.8] {idx:03d}/{args.start+len(chunk)} | hard={n_hard} easy={n_easy} form={n_form} | {time.time()-t0:.0f}s", flush=True)

    out_jsonl = BASE_DIR / "mined_lines_v48.jsonl"
    with out_jsonl.open("a" if args.append else "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"DONE CHUNK [{args.start}:{args.end}] -> total={len(records)} (hard={n_hard}, easy={n_easy}, form={n_form}) in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
