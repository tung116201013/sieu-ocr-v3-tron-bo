#!/usr/bin/env python3
"""
Chưng cất dữ liệu dòng sạch cho Flash v4.7 từ 2 Thầy lớn:
  - LightOnOCR-3-4B (ưu tiên #1)
  - PaddleOCR-VL-1.8 (#2)

Hỗ trợ 2 chế độ dùng chung 1 pipeline chuẩn (khớp 1:1 với web & sieu_ocr_preprocess.py):
  --mode toan11     : 133 trang SGK Toán 11 (2 file JSONL thầy lớn trong 04-du-lieu/)
  --mode real12mon  : 150 ảnh chụp thật 12 môn (2 file JSONL thầy lớn chạy từ Colab GPU)

Mọi ảnh đều đi qua:
  1. auto_orient_doc (doc_ori.onnx)
  2. camscanner_pro_v3 (hoặc Blackboard Top-Hat)
  3. PP-OCRv5_server_det.onnx + Pix2Text MFD (tách công thức 2D riêng vào formula_crops/)
  4. So khớp 2 Thầy lớn (LightOnOCR-3-4B + PaddleOCR-VL-1.8) + lọc chặt chống cắt chữ/rác
"""
import argparse
import difflib
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
for sub in ("flash_v4", "flash_v4_4", "flash_v4_6"):
    p = REPO_ROOT / "06-colab-training" / sub
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dataset import Vocab
from preprocess_v44 import preprocess_line_v44
from sieu_ocr_preprocess import (
    SieuOCRPreprocessor,
    camscanner_pro_v3,
    crop_rotated_line,
    load_bgr_exif,
    trim_crop_valley_strict,
)


def strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def strip_md_lines(text: str) -> List[str]:
    if not text:
        return []
    out: List[str] = []
    for raw in text.splitlines():
        s = unicodedata.normalize("NFC", raw).strip()
        if not s or s.startswith("---") or s.startswith("```") or s.startswith("|---"):
            continue
        s = re.sub(r"^(?:>\s*)+", "", s)
        s = re.sub(r"^#{1,6}\s+", "", s)
        s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
        s = re.sub(r"\*(.+?)\*", r"\1", s)
        s = re.sub(r"^[-•*>]+\s+", "", s)
        # Bỏ qua dòng có lệnh LaTeX (\frac, \sin, \mathbb...) vì Flash 1D không học LaTeX thô
        if "\\" in s:
            continue
        s = s.replace("$", "")
        s = re.sub(r"\s+", " ", s).strip()
        if 4 <= len(s) <= 92:
            out.append(s)
    return out


def strict_match_ok(hyp: str, cand: str) -> tuple[bool, float]:
    """Chốt sắt chống ghép nhầm dòng (theo audit Helium QA):
    - Phân biệt hoa/thường trên bản bỏ dấu (chặn nhầm tiêu đề IN HOA, vẫn cho sửa dấu tiếng Việt)
    - Độ dài chênh tối đa 3 ký tự và <= 10% (chặn mất tiền tố '1.9.'/'Ví dụ 5.' hoặc bơm đuôi)
    - Không kết thúc lơ lửng bằng '-'/'–'/'\\'
    """
    if not hyp or not cand or "\\" in cand:
        return False, 0.0
    if hyp[-1] in "-–—\\" or cand[-1] in "-–—\\":
        return False, 0.0
    if abs(len(hyp) - len(cand)) > min(3, max(1, int(len(hyp) * 0.10))):
        return False, 0.0
    h_na = strip_accents(hyp)
    c_na = strip_accents(cand)
    # Chặn lệch hoa/thường nghiêm trọng (vd: 'của cấp số nhân' vs 'CẤP SỐ NHÂN')
    h_up = sum(1 for ch in h_na if ch.isupper())
    c_up = sum(1 for ch in c_na if ch.isupper())
    if abs(h_up - c_up) > 2:
        return False, 0.0
    r_na = difflib.SequenceMatcher(None, h_na, c_na).ratio()
    if r_na < 0.90:
        return False, r_na
    # Đầu & cuối dòng (bỏ dấu) phải khớp ít nhất 1 trong 2 ký tự đầu
    if h_na[:2] != c_na[:2] and h_na[0] != c_na[0]:
        return False, r_na
    return True, r_na


def load_teacher_jsonl(path: Path) -> Dict[str, List[str]]:
    mp: Dict[str, List[str]] = {}
    if not path.exists():
        return mp
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if not r.get("error") and not r.get("has_cjk") and r.get("image"):
            mp[r["image"]] = strip_md_lines(r.get("text", ""))
    return mp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["toan11", "real12mon"], required=True)
    ap.add_argument("--img-dir", default="")
    ap.add_argument("--lighton-jsonl", default="")
    ap.add_argument("--paddle-jsonl", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "toan11":
        img_dir = Path(args.img_dir or "/home/antigravity/flash_v4_train/data/toan11_png/input_toan11_all")
        lighton_p = Path(args.lighton_jsonl or REPO_ROOT / "04-du-lieu/ocr-teachers-toan11-full/outputs/lightonocr_3_4b.jsonl")
        paddle_p = Path(args.paddle_jsonl or REPO_ROOT / "04-du-lieu/ocr-teachers-toan11-full/outputs/paddleocr_vl_1.8.jsonl")
        out_dir = Path(args.out_dir or "/home/antigravity/flash_v4_train/v47_real_dataset/toan11_v47")
    else:
        img_dir = Path(args.img_dir or "/home/antigravity/flash_v4_train/v47_real_dataset/oriented_150")
        lighton_p = Path(args.lighton_jsonl or "/home/antigravity/flash_v4_train/v47_real_dataset/teacher_outputs/lightonocr_3_4b_12mon.jsonl")
        paddle_p = Path(args.paddle_jsonl or "/home/antigravity/flash_v4_train/v47_real_dataset/teacher_outputs/paddleocr_vl_1.8_12mon.jsonl")
        out_dir = Path(args.out_dir or "/home/antigravity/flash_v4_train/v47_real_dataset/real12mon_v47")

    crops_dir = out_dir / "line_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    lo_map = load_teacher_jsonl(lighton_p)
    pv_map = load_teacher_jsonl(paddle_p)
    print(f"[{args.mode}] Loaded LightOn={len(lo_map)} pages | PaddleVL={len(pv_map)} pages", flush=True)

    # Tránh rò rỉ dữ liệu với tập val_toan11.jsonl
    val_pages = set()
    if args.mode == "toan11":
        val_p = Path("/home/antigravity/flash_v4_train/dataset/toan11/val_toan11.jsonl")
        if val_p.exists():
            for l in val_p.read_text(encoding="utf-8").splitlines():
                if not l.strip():
                    continue
                im = Path(json.loads(l)["image"]).name
                m = re.match(r"(\d{4})", im)
                if m:
                    val_pages.add(m.group(1) + ".png")

    det_server = Path("/home/antigravity/flash_v4_train/det_v5_test/ppocrv5_server_det.onnx")
    det_path = str(det_server) if det_server.exists() else str(REPO_ROOT / "05-models/ppocrv5_mobile_det.onnx")
    prep = SieuOCRPreprocessor(
        models_dir=str(REPO_ROOT / "05-models"),
        det_model_path=det_path,
        enable_ori=(args.mode == "toan11"),  # real12mon đã qua auto_orient_doc khi đóng gói
        enable_formula=True,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    rec_sess = ort.InferenceSession(str(REPO_ROOT / "05-models/flash_v4.6_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    vocab = Vocab(REPO_ROOT / "05-models/flash_v4.6_vocab.txt")
    vocab_set = set(vocab.tokens)

    all_pages = sorted(set(lo_map.keys()) | set(pv_map.keys()))
    if args.end > 0:
        all_pages = all_pages[args.start : args.end]
    elif args.start > 0:
        all_pages = all_pages[args.start :]
    if args.limit > 0:
        all_pages = all_pages[: args.limit]

    rows = []
    n_consensus = 0
    n_lo_only = 0
    n_pv_only = 0
    n_hard_fix = 0
    t0 = time.time()

    for pi, pg in enumerate(all_pages, 1):
        if pg in val_pages:
            continue
        im_path = img_dir / pg
        if not im_path.exists():
            continue
        lo_lines = lo_map.get(pg, [])
        pv_lines = pv_map.get(pg, [])
        if not lo_lines and not pv_lines:
            continue

        res = prep.process_image(str(im_path), max_side=1800, recognize_formulas=False)
        proc_bgr = res["processed"]
        mode_name = res["mode"]
        ih_p, iw_p = proc_bgr.shape[:2]

        for bi, item in enumerate(res["items"]):
            if item["type"] == "formula":
                continue
            box = item["box"]
            bx0 = float(box["cx"] - box["w"] / 2.0)
            bx1 = float(box["cx"] + box["w"] / 2.0)
            if bx0 <= 6 or bx1 >= iw_p - 6:
                continue

            crop = item["crop"]
            ch, cw = crop.shape[:2]
            if ch < 16 or ch > 160 or cw < 40:
                continue
            aspect = cw / max(ch, 1)
            if aspect < 1.5 or aspect > 22.0:
                continue

            # Kiểm tra mật độ mực & viền trái/phải tránh cắt đứt chữ
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            ink = (gray < 180).astype(np.float32)
            ink_ratio = float(ink.mean())
            if ink_ratio < 0.025 or ink_ratio > 0.58:
                continue
            lr_ink = max(float(ink[:, :2].mean()), float(ink[:, -2:].mean()))
            if lr_ink > 0.18:
                continue

            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            chw = preprocess_line_v44(rgb, img_h=48, max_w=1024, pad_multiple=4)
            logits = rec_sess.run(None, {rec_sess.get_inputs()[0].name: chw[None].astype(np.float32)})[0][:, 0, :]
            hyp = vocab.decode_ctc_greedy(logits.argmax(axis=-1).tolist()).strip()
            if len(hyp) < 4:
                continue

            # So khớp CHẶT với 2 Thầy lớn (theo audit Helium QA)
            best_lo, r_lo = "", 0.0
            for cand in lo_lines:
                ok, r = strict_match_ok(hyp, cand)
                if ok and r > r_lo:
                    r_lo, best_lo = r, cand

            best_pv, r_pv = "", 0.0
            for cand in pv_lines:
                ok, r = strict_match_ok(hyp, cand)
                if ok and r > r_pv:
                    r_pv, best_pv = r, cand

            chosen, src_tag = "", ""
            if best_lo and best_pv:
                # Cả 2 Thầy lớn cùng bắt được -> yêu cầu đồng thuận rất chặt (>= 0.96, ưu tiên LightOn)
                agree = difflib.SequenceMatcher(None, best_lo, best_pv).ratio()
                # Cấm 2 thầy làm mất chữ Đ/đ (vd: HĐ1 -> HỖ1, rađian -> radian)
                drop_dd = (hyp.count("Đ") > best_lo.count("Đ")) or (hyp.count("đ") > best_lo.count("đ"))
                if agree >= 0.96 and not drop_dd:
                    chosen = best_lo
                    src_tag = "dual_teacher_consensus"
                    n_consensus += 1
            elif best_lo and r_lo >= 0.96 and hyp == best_lo:
                chosen = best_lo
                src_tag = "lighton_3_4b"
                n_lo_only += 1
            elif best_pv and r_pv >= 0.96 and hyp == best_pv:
                chosen = best_pv
                src_tag = "paddleocr_vl_1.8"
                n_pv_only += 1

            if not chosen or len(chosen) < 4 or len(chosen) > 90:
                continue
            if any(c not in vocab_set for c in chosen):
                continue

            stem = Path(pg).stem[:40]
            out_img = crops_dir / f"{stem}_b{bi:03d}.png"
            cv2.imwrite(str(out_img), crop)
            is_fix = hyp != chosen
            if is_fix:
                n_hard_fix += 1
            rows.append({
                "image": str(out_img),
                "text": chosen,
                "flash_v46_hyp": hyp,
                "page": pg,
                "mode": mode_name,
                "w": int(cw),
                "h": int(ch),
                "source": src_tag,
                "r_lo": round(r_lo, 3),
                "r_pv": round(r_pv, 3),
                "hard_fix": is_fix,
            })

        if pi % 15 == 0 or pi == len(all_pages):
            print(f"[{args.mode}] {pi:03d}/{len(all_pages)} pages | lines={len(rows)} (consensus={n_consensus}, lo={n_lo_only}, pv={n_pv_only}, fixes={n_hard_fix}) | {time.time()-t0:.0f}s", flush=True)

    out_m = out_dir / f"train_{args.mode}_dual_teacher.jsonl"
    with out_m.open("a" if args.append else "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"DONE [{args.mode}] -> {out_m} | chunk_total={len(rows)} | consensus={n_consensus} | hard_fixes={n_hard_fix}", flush=True)


if __name__ == "__main__":
    main()
