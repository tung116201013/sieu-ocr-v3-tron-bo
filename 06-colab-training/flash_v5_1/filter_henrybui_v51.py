#!/usr/bin/env python3
"""
Lọc sạch nguồn viết tay HenryBui (6.552 dòng, QA thô 93.33%) lên >= 98% cho Flash v5.1:
1. Lọc cắt biên trái/phải (lr_ink <= 0.10) để triệt tiêu lỗi cắt cụt chữ đầu/cuối dòng.
2. Chạy Flash v5.0 INT8 kiểm tra đối chiếu: giữ các dòng có độ tương đồng case-sensitive >= 0.88
   (vừa loại sạch lỗi gán nhãn/rác, vừa giữ được hàng nghìn dòng viết tay thật giúp Flash v5.1 học nét viết tay mới!).
"""
import json
import random
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
for sub in ("flash_v4", "flash_v4_4"):
    p = str(REPO_ROOT / "06-colab-training" / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset import Vocab
from preprocess_v44 import preprocess_line_v44

HW_DIR = Path("/home/antigravity/flash_v4_train/v51_dataset/hf_handwriting")


def main():
    items = [json.loads(l) for l in (HW_DIR / "hf_hw_clean.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hb = [x for x in items if x["source"] == "henrybui"]
    print(f"Loaded {len(hb)} henrybui items", flush=True)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(REPO_ROOT / "05-models/flash_v5.0_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    vocab = Vocab(REPO_ROOT / "05-models/flash_v5.0_vocab.txt")

    kept = []
    drop_edge = 0
    drop_sim = 0
    t0 = time.time()

    for i, r in enumerate(hb, 1):
        p = HW_DIR / "crops" / Path(r["img"]).name
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # Adaptive darkness check on left/right 2px border
        med = float(np.median(gray))
        ink = (gray < max(40.0, med - 35.0)).astype(np.float32)
        lr_ink = max(float(ink[:, :2].mean()), float(ink[:, -2:].mean()))
        if lr_ink > 0.10:
            drop_edge += 1
            continue

        chw = preprocess_line_v44(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), img_h=48, max_w=1024, pad_multiple=4)
        logits = sess.run(None, {in_name: chw[None].astype(np.float32)})[0][:, 0, :]
        hyp = vocab.decode_ctc_greedy(logits.argmax(axis=-1).tolist()).strip()
        gt = r["text"]
        sim = SequenceMatcher(None, hyp, gt).ratio()
        if sim < 0.88:
            drop_sim += 1
            continue

        out = dict(r)
        out["flash_v50"] = hyp
        out["sim"] = round(sim, 4)
        out["is_fix"] = (hyp != gt)
        kept.append(out)

        if i % 1000 == 0 or i == len(hb):
            print(f"[HenryBui filter] {i}/{len(hb)} | kept={len(kept)} drop_edge={drop_edge} drop_sim={drop_sim} | {time.time()-t0:.1f}s", flush=True)

    out_p = HW_DIR / "henrybui_strict_v51.jsonl"
    with out_p.open("w", encoding="utf-8") as fw:
        for r in kept:
            fw.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_fix = sum(1 for r in kept if r["is_fix"])
    print(f"DONE! Saved {len(kept)} strict HenryBui lines ({n_fix} hard_fixes) -> {out_p}", flush=True)

    rng = random.Random(5101)
    qa = rng.sample(kept, min(30, len(kept)))
    qa_p = HW_DIR / "qa_henrybui_strict.jsonl"
    with qa_p.open("w", encoding="utf-8") as fw:
        for idx, r in enumerate(qa):
            fw.write(json.dumps({
                "idx": idx,
                "path": str(HW_DIR / "crops" / Path(r["img"]).name),
                "text": r["text"],
                "flash_v50": r["flash_v50"],
                "sim": r["sim"],
            }, ensure_ascii=False) + "\n")
    print(f"Saved 30 QA samples -> {qa_p}", flush=True)


if __name__ == "__main__":
    main()
