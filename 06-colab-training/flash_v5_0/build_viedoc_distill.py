#!/usr/bin/env python3
"""
Giai đoạn 2 (Flash v5.0): Cắt dòng & Chưng cất dấu thanh tiếng Việt từ VieDocOCR-Benchmark
(mdpvi: ảnh chụp SGK/đề thi/slide + meddies: văn bản A4 & bảng biểu đa phông chữ).
- Dùng PP-OCRv5_mobile_det.onnx + CamScanner Pro v3 (khớp 1:1 với web).
- Đối chiếu chéo Flash v4.8 INT8 vs OCeanpaRk-small-v1 (lỗi dấu chỉ 0.27%):
  1) AGREE: Flash v4.8 == OCeanpaRk (độ sạch ~99.5%).
  2) DIA_FIX: Khung chữ bỏ dấu giống nhau >= 0.96, OCeanpaRk khác dấu thanh & có tỷ lệ từ điển tiếng Việt
     cao hơn hoặc bằng Flash v4.8 -> chưng cất sửa lỗi dấu thanh siêu chuẩn!
- Xuất 2 bảng QA (50 dòng: ưu tiên 35 DIA_FIX + 15 AGREE) để Helium QA duyệt >= 97%.
"""
import argparse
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
from PIL import Image, ImageDraw, ImageFont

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
OUT_DIR = Path("/home/antigravity/flash_v4_train/v50_dataset/viedoc_distill")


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-mdpvi", type=int, default=110)
    ap.add_argument("--max-meddies", type=int, default=110)
    args = ap.parse_args()

    crops_dir = OUT_DIR / "images"
    qa_dir = OUT_DIR / "qa_sheets"
    crops_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    vi_dict = load_vi_dict()
    vocab = Vocab(REPO / "05-models/flash_v4.8_vocab.txt")
    vocab_set = set(vocab.tokens)

    # 1. Preprocessor (PP-OCRv5 mobile det khớp 1:1 web + tốc độ nhanh trên CPU)
    prep = SieuOCRPreprocessor(
        models_dir=str(REPO / "05-models"),
        det_model_path=str(REPO / "05-models/ppocrv5_mobile_det.onnx"),
        enable_ori=False,
        enable_formula=False,
    )

    # 2. Flash v4.8 INT8
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    f48_sess = ort.InferenceSession(str(REPO / "05-models/flash_v4.8_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    f48_in = f48_sess.get_inputs()[0].name

    # 3. OCeanpaRk-small-v1 (Paddle 3.3.1, lỗi dấu chỉ 0.27%)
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

    # Thu danh sách ảnh mdpvi + meddies
    rng = random.Random(5050)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    mdpvi_imgs = sorted([p for p in (VIEDOC_DIR / "mdpvi/images").glob("*") if p.suffix.lower() in exts])
    med_imgs = sorted([p for p in (VIEDOC_DIR / "meddies/images").glob("*") if p.suffix.lower() in exts])
    rng.shuffle(mdpvi_imgs)
    rng.shuffle(med_imgs)
    pages = [("mdpvi", p) for p in mdpvi_imgs[: args.max_mdpvi]] + [("meddies", p) for p in med_imgs[: args.max_meddies]]
    print(f"[VieDoc Distill] Processing {len(pages)} pages (mdpvi={min(len(mdpvi_imgs), args.max_mdpvi)}, meddies={min(len(med_imgs), args.max_meddies)})", flush=True)

    rows = []
    n_agree, n_dia_fix = 0, 0
    t0 = time.time()

    for pi, (subset, im_p) in enumerate(pages, 1):
        bgr = load_bgr_exif(str(im_p), max_side=1600)
        if bgr is None:
            continue
        proc_bgr, mode_name, is_bb, board_mask = camscanner_pro_v3(bgr)
        ih, iw = proc_bgr.shape[:2]
        tboxes = prep.detect_text_boxes(proc_bgr, is_bb=is_bb, board_mask=board_mask)

        # Giới hạn tối đa 22 dòng/trang để trải đều nhiều trang đa phông chữ & không vượt timeout
        if len(tboxes) > 22:
            tboxes = rng.sample(tboxes, 22)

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

            # Chạy Flash v4.8
            chw = preprocess_line_v44(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), img_h=48, max_w=1024, pad_multiple=4)
            lg = f48_sess.run(None, {f48_in: chw[None].astype(np.float32)})[0][:, 0, :]
            t48 = unicodedata.normalize("NFC", vocab.decode_ctc_greedy(lg.argmax(axis=-1).tolist()).strip())
            if len(t48) < 5 or len(t48) > 84:
                continue

            # Chạy OCeanpaRk-small-v1 (lỗi dấu chỉ 0.27%)
            top = run_op(crop)
            if len(top) < 5 or len(top) > 84 or any(c not in vocab_set for c in top):
                continue

            chosen, tag = "", ""
            if t48 == top:
                if vi_ratio(top, vi_dict) >= 0.88:
                    chosen, tag = top, "viedoc_agree"
                    n_agree += 1
            else:
                # Khung không dấu khớp rất chặt (>= 0.97) -> chỉ khác dấu thanh / chữ đ!
                if abs(len(t48) - len(top)) <= 1:
                    r_na = difflib.SequenceMatcher(None, strip_accents(t48), strip_accents(top)).ratio()
                    if r_na >= 0.97 and vi_ratio(top, vi_dict) >= 0.95 and vi_ratio(top, vi_dict) >= vi_ratio(t48, vi_dict):
                        # Bảo vệ không làm mất Đ/đ nếu Flash đã đúng
                        if not (t48.count("Đ") > top.count("Đ") or t48.count("đ") > top.count("đ")):
                            chosen, tag = top, "viedoc_ocean_dia_fix"
                            n_dia_fix += 1

            if not chosen:
                continue
            out_im = crops_dir / f"{subset}_p{pi:03d}_b{bi:02d}.jpg"
            cv2.imwrite(str(out_im), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            rows.append({
                "image": str(out_im),
                "text": chosen,
                "flash_v48": t48,
                "source": tag,
                "subset": subset,
                "hard_fix": (tag == "viedoc_ocean_dia_fix"),
                "w": int(cw),
                "h": int(ch),
            })

        if pi % 25 == 0 or pi == len(pages):
            print(f"[VieDoc Distill] {pi:03d}/{len(pages)} pages | total={len(rows)} (agree={n_agree}, dia_fix={n_dia_fix}) | {time.time()-t0:.0f}s", flush=True)

    out_jsonl = OUT_DIR / "train_viedoc_distill.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"[VIEDOC DONE] {len(rows)} lines (agree={n_agree}, dia_fix={n_dia_fix}) -> {out_jsonl}", flush=True)

    # Xuất 2 bảng QA (50 dòng: ưu tiên 35 dia_fix + 15 agree)
    fixes = [r for r in rows if r["hard_fix"]]
    agrees = [r for r in rows if not r["hard_fix"]]
    sample = rng.sample(fixes, min(35, len(fixes))) + rng.sample(agrees, min(15, len(agrees)))
    rng.shuffle(sample)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    for si in range(0, len(sample), 25):
        chunk = sample[si : si + 25]
        W, ROW_H = 1480, 86
        cv_im = Image.new("RGB", (W, len(chunk) * ROW_H + 34), (255, 255, 255))
        dr = ImageDraw.Draw(cv_im)
        dr.text((12, 8), f"VIEDOC + OCEANPARK DIA-FIX QA SHEET {si//25 + 1} ({len(chunk)} lines)", fill=(0, 0, 140), font=font)
        for idx, r in enumerate(chunk):
            y = 34 + idx * ROW_H
            dr.line([(0, y), (W, y)], fill=(210, 210, 210), width=1)
            im = Image.open(r["image"]).convert("RGB")
            sc = min(44.0 / im.height, 700.0 / im.width, 1.0)
            im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)
            cv_im.paste(im, (10, y + 8))
            dr.text((10, y + 58), f"#{si+idx+1:02d} [{r['subset']}|{'DIA_FIX' if r['hard_fix'] else 'AGREE'}]", fill=(90, 90, 90), font=font_sm)
            dr.text((725, y + 10), f"GOLD: {r['text']}", fill=(0, 100, 0), font=font)
            if r["hard_fix"]:
                dr.text((725, y + 38), f"v4.8: {r['flash_v48']}", fill=(180, 60, 0), font=font_sm)
        out_q = qa_dir / f"viedoc_qa_sheet{si//25 + 1}.jpg"
        cv_im.save(out_q, quality=92)
        print("Saved QA sheet:", out_q, flush=True)


if __name__ == "__main__":
    main()
