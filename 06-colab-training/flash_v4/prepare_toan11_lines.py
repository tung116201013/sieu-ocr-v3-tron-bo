#!/usr/bin/env python3
"""
Giai đoạn 2A: Cắt dòng từ 133 trang SGK Toán 11 bằng det_v3.onnx,
dùng teacher dzngo_w8 nhận diện thô và căn chỉnh (align) với Gold Standard
để tạo tập dòng (line-crop) sạch, chia train/val cố định theo TRANG.
"""

import argparse
import json
import os
import re
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper
from rapidfuzz import fuzz
from shapely.geometry import Polygon


REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
MODELS_DIR = REPO_ROOT / "05-models"
GOLD_DIR = REPO_ROOT / "04-du-lieu/ocr-teachers-toan11-full/gold_standard"
DEFAULT_IMG_DIR = Path("/home/antigravity/flash_v4_train/data/toan11_png/input_toan11_all")
DEFAULT_OUT_DIR = Path("/home/antigravity/flash_v4_train/dataset/toan11")


def load_vocab(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [l for l in lines if len(l) > 0]


def make_ort_session(path: Path, threads: int = 4):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def detect_lines_det_v3(det_sess, img_bgr: np.ndarray, max_side: int = 1280, thresh: float = 0.3, box_thresh: float = 0.5, unclip_ratio: float = 1.6):
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    rw = max(32, int(round(w * scale)))
    rh = max(32, int(round(h * scale)))
    pw = max(32, ((rw + 31) // 32) * 32)
    ph = max(32, ((rh + 31) // 32) * 32)

    resized = cv2.resize(img_bgr, (rw, rh), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    canvas = np.ones((ph, pw, 3), dtype=np.float32)
    canvas[:rh, :rw] = rgb

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (canvas - mean) / std
    inp = np.transpose(norm, (2, 0, 1))[None, ...]

    in_name = det_sess.get_inputs()[0].name
    prob = det_sess.run(None, {in_name: inp})[0][0, 0]  # (ph, pw)
    prob = prob[:rh, :rw]

    bitmap = (prob > thresh).astype(np.uint8)
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    sx = w / float(rw)
    sy = h / float(rh)

    for cnt in contours:
        if len(cnt) < 4:
            continue
        pts = cnt.reshape(-1, 2)
        if cv2.contourArea(pts) < 12:
            continue

        # Score inside polygon
        x0, y0, bw, bh = cv2.boundingRect(pts)
        mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(mask, [pts - np.array([x0, y0])], 1)
        score = float(cv2.mean(prob[y0:y0 + bh, x0:x0 + bw], mask)[0])
        if score < box_thresh:
            continue

        # Unclip
        try:
            poly = Polygon(pts)
            if not poly.is_valid or poly.area <= 0:
                continue
            dist = poly.area * unclip_ratio / max(poly.length, 1e-6)
            offset = pyclipper.PyclipperOffset()
            offset.AddPath(pts.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            expanded = offset.Execute(dist)
            if not expanded:
                continue
            exp_pts = np.array(expanded[0], dtype=np.float32)
        except Exception:
            exp_pts = pts.astype(np.float32)

        ex1 = max(0, int(np.floor(exp_pts[:, 0].min() * sx)) - 2)
        ey1 = max(0, int(np.floor(exp_pts[:, 1].min() * sy)) - 2)
        ex2 = min(w, int(np.ceil(exp_pts[:, 0].max() * sx)) + 2)
        ey2 = min(h, int(np.ceil(exp_pts[:, 1].max() * sy)) + 2)
        ew, eh = ex2 - ex1, ey2 - ey1
        if ew < 20 or eh < 12 or eh > 160:
            continue
        boxes.append((ex1, ey1, ex2, ey2, score))

    # Sort top-to-bottom, left-to-right (group by y-band)
    boxes.sort(key=lambda b: (b[1] // 14, b[0]))
    return boxes


class DzngoTeacher:
    def __init__(self, threads: int = 4):
        self.enc = make_ort_session(MODELS_DIR / "encoder_w8.onnx", threads)
        self.init = make_ort_session(MODELS_DIR / "decoder_init_w8.onnx", threads)
        self.step = make_ort_session(MODELS_DIR / "decoder_step_w8.onnx", threads)
        self.vocab = load_vocab(MODELS_DIR / "dz_vocab.txt")

    def recognize(self, crop_bgr: np.ndarray):
        h, w = crop_bgr.shape[:2]
        nh = 32
        raw_w = max(16, int(round(nh * w / max(1, h))))
        raw_w = min(512, raw_w)
        nw = max(32, ((raw_w + 9) // 10) * 10)
        nw = min(512, nw)
        draw_w = min(nw, raw_w)

        resized = cv2.resize(crop_bgr, (draw_w, nh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        canvas = np.ones((nh, nw, 3), dtype=np.float32)
        canvas[:, :draw_w] = rgb
        inp = np.transpose(canvas, (2, 0, 1))[None, ...]

        memory = self.enc.run(None, {"image": inp})[0]
        cross_k, cross_v = self.init.run(None, {"memory": memory})

        n_layers, n_heads, _, head_dim = cross_k.shape
        past_k = np.zeros((n_layers, n_heads, 0, head_dim), dtype=np.float32)
        past_v = np.zeros((n_layers, n_heads, 0, head_dim), dtype=np.float32)
        cur_tok = np.array([1], dtype=np.int64)
        max_seq = min(120, max(24, int(nw / 4.2)))

        chars = []
        confs = []
        for step in range(max_seq):
            logits, next_k, next_v = self.step.run(
                None,
                {
                    "token": cur_tok,
                    "pos": np.array([step], dtype=np.int64),
                    "past_k": past_k,
                    "past_v": past_v,
                    "cross_k": cross_k,
                    "cross_v": cross_v,
                },
            )
            # Softmax
            logits = logits[: len(self.vocab)].copy()
            logits[0] = -1e9
            logits[1] = -1e9
            logits[3] = -1e9
            best_id = int(np.argmax(logits))
            if best_id == 2:
                break
            e = np.exp(logits - logits[best_id])
            prob = float(1.0 / np.sum(e))
            chars.append(self.vocab[best_id])
            confs.append(prob)
            past_k, past_v = next_k, next_v
            cur_tok = np.array([best_id], dtype=np.int64)

        text = "".join(chars).strip()
        conf = float(np.mean(confs)) if confs else 0.0
        return text, conf


def clean_gold_lines(md_text: str):
    """Extract clean plain-text candidate lines/segments from a Gold Standard markdown page."""
    # Remove HTML comments
    text = re.sub(r"<!--.*?-->", " ", md_text, flags=re.DOTALL)
    # Skip display math blocks
    text = re.sub(r"\$\$.*?\$\$", "\n", text, flags=re.DOTALL)

    candidates = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Skip markdown table borders
        if re.match(r"^\|?[\s\-:|]+\|?$", line):
            continue
        # Skip complex 2D LaTeX lines
        if any(tok in line for tok in [r"\frac", r"\begin", r"\end", r"\sum", r"\int", r"\sqrt", r"\lim", r"\overrightarrow", r"\widehat", r"\overline", r"\underline"]):
            continue
        # Strip markdown headings / bold / italic / blockquote
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"^>\s*", "", line)
        line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
        line = re.sub(r"\*(.*?)\*", r"\1", line)
        line = re.sub(r"`(.*?)`", r"\1", line)
        # Strip simple inline $...$ if it only contains simple alphanumeric/operators
        if "$" in line:
            if re.search(r"\\[a-zA-Z]+", line):
                continue
            line = line.replace("$", "")
        line = unicodedata.normalize("NFC", line)
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) >= 2:
            candidates.append(line)
            # Also split table cells if pipe-separated
            if "|" in line:
                for cell in line.split("|"):
                    cell = cell.strip()
                    if len(cell) >= 2:
                        candidates.append(cell)
    return candidates


def fold_vi(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    out = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return out.replace("đ", "d").replace("Đ", "D").lower()


def align_teacher_to_gold(pred: str, gold_candidates: list[str], allowed_chars: set[str]):
    pred = unicodedata.normalize("NFC", re.sub(r"\s+", " ", pred)).strip()
    if len(pred) < 2:
        return None, 0.0

    best_text = None
    best_score = 0.0
    pred_fold = fold_vi(pred)

    for cand in gold_candidates:
        # Full line comparison
        r_exact = fuzz.ratio(pred, cand) / 100.0
        r_fold = fuzz.ratio(pred_fold, fold_vi(cand)) / 100.0
        score = 0.65 * r_exact + 0.35 * r_fold
        if score > best_score:
            best_score = score
            best_text = cand

        # If cand is much longer than pred, try sliding word window alignment
        if len(cand) > len(pred) * 1.25 and len(pred) >= 6:
            words = cand.split()
            n_pred_words = max(1, len(pred.split()))
            for win in range(max(1, n_pred_words - 2), min(len(words), n_pred_words + 3) + 1):
                for i in range(0, len(words) - win + 1):
                    sub = " ".join(words[i : i + win])
                    if abs(len(sub) - len(pred)) > max(6, int(len(pred) * 0.35)):
                        continue
                    s_exact = fuzz.ratio(pred, sub) / 100.0
                    s_fold = fuzz.ratio(pred_fold, fold_vi(sub)) / 100.0
                    s = 0.65 * s_exact + 0.35 * s_fold
                    if s > best_score:
                        best_score = s
                        best_text = sub

    if best_text is None or best_score < 0.74:
        return None, best_score

    # Normalize dashes/quotes to match flash_vocab
    best_text = (
        best_text.replace("–", "-")
        .replace("—", "-")
        .replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
    )
    # Check character coverage
    if any(ch not in allowed_chars for ch in best_text):
        return None, best_score
    return best_text, best_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-dir", type=Path, default=DEFAULT_IMG_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit-pages", type=int, default=0)
    parser.add_argument("--max-seconds", type=int, default=450)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = args.out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "pages_cache.jsonl"

    vocab = load_vocab(MODELS_DIR / "flash_vocab.txt")
    allowed_chars = set(vocab) - {"<blank>"}

    det_sess = make_ort_session(MODELS_DIR / "det_v3.onnx", args.threads)
    teacher = DzngoTeacher(args.threads)

    gold_files = sorted(GOLD_DIR.glob("*.md"))
    if args.limit_pages > 0:
        gold_files = gold_files[: args.limit_pages]

    # Deterministic page-level split: every 9th page -> val (~15 pages val, ~118 pages train)
    val_pages = {gf.stem for idx, gf in enumerate(gold_files) if idx % 9 == 4}

    done_pages = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_pages[obj["page"]] = obj

    t0 = time.time()
    newly_done = 0

    with cache_path.open("a", encoding="utf-8") as cache_f:
        for idx, gf in enumerate(gold_files):
            page_id = gf.stem
            if page_id in done_pages:
                continue
            if args.max_seconds > 0 and (time.time() - t0) >= args.max_seconds:
                print(f"[Budget] Stopping at {len(done_pages)}/{len(gold_files)} pages (elapsed={time.time()-t0:.1f}s).", flush=True)
                break

            img_path = args.img_dir / f"{page_id}.png"
            if not img_path.exists():
                continue
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue

            gold_candidates = clean_gold_lines(gf.read_text(encoding="utf-8"))
            boxes = detect_lines_det_v3(det_sess, img_bgr) if gold_candidates else []
            page_recs = []

            for b_idx, (x1, y1, x2, y2, det_score) in enumerate(boxes):
                crop = img_bgr[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                pred_text, conf = teacher.recognize(crop)
                if conf < 0.55 or len(pred_text) < 2:
                    continue

                aligned_text, sim = align_teacher_to_gold(pred_text, gold_candidates, allowed_chars)
                if not aligned_text:
                    continue

                crop_name = f"{page_id}_{b_idx:03d}.png"
                crop_path = crops_dir / crop_name
                cv2.imwrite(str(crop_path), crop)

                page_recs.append(
                    {
                        "image": str(crop_path),
                        "text": aligned_text,
                        "source": "toan11_gold",
                        "page": page_id,
                        "teacher_pred": pred_text,
                        "teacher_conf": round(conf, 4),
                        "align_sim": round(sim, 4),
                        "w": int(x2 - x1),
                        "h": int(y2 - y1),
                    }
                )

            page_obj = {"page": page_id, "boxes": len(boxes), "records": page_recs}
            done_pages[page_id] = page_obj
            cache_f.write(json.dumps(page_obj, ensure_ascii=False) + "\n")
            cache_f.flush()
            newly_done += 1

            if len(done_pages) % 20 == 0 or len(done_pages) == len(gold_files):
                dt = time.time() - t0
                tot_k = sum(len(v["records"]) for v in done_pages.values())
                print(
                    f"[{len(done_pages)}/{len(gold_files)}] kept={tot_k} (+{newly_done} pages in {dt:.1f}s)",
                    flush=True,
                )

    train_records = []
    val_records = []
    total_boxes = 0
    for gf in gold_files:
        p = done_pages.get(gf.stem)
        if not p:
            continue
        total_boxes += p["boxes"]
        if gf.stem in val_pages:
            val_records.extend(p["records"])
        else:
            train_records.extend(p["records"])

    (args.out_dir / "train_toan11.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_records) + ("\n" if train_records else ""),
        encoding="utf-8",
    )
    (args.out_dir / "val_toan11.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_records) + ("\n" if val_records else ""),
        encoding="utf-8",
    )
    stats = {
        "pages_done": len(done_pages),
        "pages_total": len(gold_files),
        "val_pages": sorted(val_pages),
        "total_boxes": total_boxes,
        "total_kept": len(train_records) + len(val_records),
        "train_lines": len(train_records),
        "val_lines": len(val_records),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
