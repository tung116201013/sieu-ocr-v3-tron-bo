#!/usr/bin/env python3
"""
Mở rộng chưng cất dấu thanh từ VieDocOCR/meddies (140 trang mới [55:195], 0% trùng v5.0)
bằng Flash v5.0 INT8 + OCeanpaRk-small-v1 (Paddle 3.3.1).
Chỉ giữ nhóm AGREE và meddies|DIA_FIX (đã được Helium QA xác nhận 100.00% ĐẠT ở v5.0).
"""
import difflib
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import paddle.inference as paddle_infer

REPO = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
for sub in ("flash_v4", "flash_v4_4", "flash_v4_6"):
    p = str(REPO / "06-colab-training" / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset import Vocab
from preprocess_v44 import preprocess_line_v44
from sieu_ocr_preprocess import SieuOCRPreprocessor, camscanner_pro_v3, crop_rotated_line, load_bgr_exif, trim_crop_valley_strict

VIEDOC_DIR = Path("/home/antigravity/flash_v4_train/hf_resources/viedococr_benchmark")
OP_DIR = Path("/home/antigravity/flash_v4_train/hf_resources/oceanpark_small_v1")
OUT_DIR = Path("/home/antigravity/flash_v4_train/v51_dataset/viedoc_meddies_v51")


def strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


def load_vi_dict():
    p = REPO / "04-du-lieu/am_tiet_vi.txt"
    return {unicodedata.normalize("NFC", l.strip().lower()) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


def vi_ratio(text: str, vi_dict: set) -> float:
    toks = re.findall(r"[A-Za-zÀ-ỹ]+", text)
    if not toks:
        return 0.0
    return sum(1 for t in toks if t.lower() in vi_dict) / len(toks)


def main():
    crops_dir = OUT_DIR / "images"
    crops_dir.mkdir(parents=True, exist_ok=True)
    vi_dict = load_vi_dict()
    vocab = Vocab(REPO / "05-models/flash_v5.0_vocab.txt")
    vocab_set = set(vocab.tokens)

    prep = SieuOCRPreprocessor(
        models_dir=str(REPO / "05-models"),
        det_model_path=str(REPO / "05-models/ppocrv5_mobile_det.onnx"),
        enable_ori=False,
        enable_formula=False,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    f_sess = ort.InferenceSession(str(REPO / "05-models/flash_v5.0_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    f_in = f_sess.get_inputs()[0].name

    keys = [""] + [l.rstrip("\r\n") for l in (OP_DIR / "ppocr_keys.txt").read_text(encoding="utf-8").splitlines()] + [" "]
    cfg = paddle_infer.Config(str(OP_DIR / "inference.json"), str(OP_DIR / "inference.pdiparams"))
    cfg.disable_gpu()
    cfg.set_cpu_math_library_num_threads(4)
    cfg.disable_glog_info()
    predictor = paddle_infer.create_predictor(cfg)
    op_in = predictor.get_input_handle(predictor.get_input_names()[0])
    op_out = predictor.get_output_handle(predictor.get_output_names()[0])

    def run_op(bgr):
        h, w = bgr.shape[:2]
        nw = max(16, min(1024, int(round(w * (48.0 / max(1, h))))))
        rs = cv2.resize(bgr, (nw, 48), interpolation=cv2.INTER_CUBIC)
        x = ((rs.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None].copy()
        op_in.copy_from_cpu(x)
        predictor.run()
        pr = op_out.copy_to_cpu()
        ids = pr[0].argmax(axis=-1).tolist()
        out, prev = [], 0
        for idx in ids:
            if idx != 0 and idx != prev and idx < len(keys):
                out.append(keys[idx])
            prev = idx
        return unicodedata.normalize("NFC", "".join(out).strip())

    rng = random.Random(5050)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    mdpvi_imgs = sorted([p for p in (VIEDOC_DIR / "mdpvi/images").glob("*") if p.suffix.lower() in exts])
    med_imgs = sorted([p for p in (VIEDOC_DIR / "meddies/images").glob("*") if p.suffix.lower() in exts])
    rng.shuffle(mdpvi_imgs)
    rng.shuffle(med_imgs)
    pages = med_imgs[55:195]  # 140 trang meddies mới 100%
    print(f"[Meddies v5.1] Processing {len(pages)} new pages...", flush=True)

    rows = []
    n_agree = n_dia = 0
    t0 = time.time()

    for pi, im_p in enumerate(pages, 1):
        bgr = load_bgr_exif(str(im_p), max_side=1600)
        if bgr is None:
            continue
        proc_bgr, _, is_bb, board_mask = camscanner_pro_v3(bgr)
        ih, iw = proc_bgr.shape[:2]
        tboxes = prep.detect_text_boxes(proc_bgr, is_bb=is_bb, board_mask=board_mask)
        if len(tboxes) > 18:
            tboxes = rng.sample(tboxes, 18)

        for bi, box in enumerate(tboxes):
            bx0, bx1 = float(box["cx"] - box["w"] / 2.0), float(box["cx"] + box["w"] / 2.0)
            if bx0 <= 6 or bx1 >= iw - 6:
                continue
            crop = trim_crop_valley_strict(crop_rotated_line(proc_bgr, box))
            ch, cw = crop.shape[:2]
            if ch < 18 or ch > 140 or cw < 50:
                continue
            aspect = cw / max(ch, 1)
            if aspect < 1.8 or aspect > 18.0:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            ink = (gray < 180).astype(np.float32)
            ir = float(ink.mean())
            if ir < 0.03 or ir > 0.55:
                continue
            if max(float(ink[:, :2].mean()), float(ink[:, -2:].mean())) > 0.14:
                continue
            if max(float(ink[:2, :].mean()), float(ink[-2:, :].mean())) > 0.08:
                continue

            chw = preprocess_line_v44(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), img_h=48, max_w=1024, pad_multiple=4)
            lg = f_sess.run(None, {f_in: chw[None].astype(np.float32)})[0][:, 0, :]
            f_txt = unicodedata.normalize("NFC", vocab.decode_ctc_greedy(lg.argmax(axis=-1).tolist()).strip())
            if len(f_txt) < 5:
                continue
            op_txt = run_op(crop)
            if len(op_txt) < 5 or any(c not in vocab_set for c in op_txt):
                continue

            tag = None
            if f_txt == op_txt and vi_ratio(op_txt, vi_dict) >= 0.70:
                tag = "AGREE"
                n_agree += 1
            else:
                nf, no = strip_accents(f_txt).lower(), strip_accents(op_txt).lower()
                if difflib.SequenceMatcher(None, nf, no).ratio() >= 0.96 and f_txt != op_txt:
                    if vi_ratio(op_txt, vi_dict) >= vi_ratio(f_txt, vi_dict) and vi_ratio(op_txt, vi_dict) >= 0.80:
                        tag = "DIA_FIX"
                        n_dia += 1
            if not tag:
                continue

            cid = f"med51_{pi:03d}_b{bi:02d}.jpg"
            cv2.imwrite(str(crops_dir / cid), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append({
                "img": f"med51/{cid}",
                "text": op_txt,
                "flash_v50": f_txt,
                "tag": tag,
                "source": "meddies_v51",
                "w": int(cw),
                "h": int(ch),
            })

        if pi % 20 == 0 or pi == len(pages):
            print(f"[Meddies v5.1] {pi:03d}/{len(pages)} | AGREE={n_agree} DIA_FIX={n_dia} | {time.time()-t0:.0f}s", flush=True)

    out_p = OUT_DIR / "meddies_v51_clean.jsonl"
    with out_p.open("w", encoding="utf-8") as fw:
        for r in rows:
            fw.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"DONE! Saved {len(rows)} lines (AGREE={n_agree}, DIA_FIX={n_dia}) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
