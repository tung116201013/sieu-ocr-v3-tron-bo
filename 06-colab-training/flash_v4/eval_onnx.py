#!/usr/bin/env python3
"""
Đánh giá model CTC ONNX (tự động nhận diện H=32 C=1 cũ hoặc H=48 C=3/C=1 mới).

Hỗ trợ 2 chế độ:
  --mode samples   : đánh giá 6 ảnh mẫu trong 04-du-lieu/samples/ (dùng det_v3.onnx cho ảnh nhiều dòng)
  --mode manifest  : đánh giá trực tiếp tập dòng JSONL ({"image": ..., "text": ...})

Tính 4 chỉ số chuẩn:
  - CER (%)
  - WER (%)
  - Diacritic Error Rate (%) — tỷ lệ nguyên âm / đ có base letter khớp nhưng sai dấu tiếng Việt
  - Tốc độ trung bình ms/dòng
"""

import argparse
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper
from shapely.geometry import Polygon


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOCAB = REPO_ROOT / "05-models" / "flash_vocab.txt"
DEFAULT_DET_ONNX = REPO_ROOT / "05-models" / "det_v3.onnx"
DEFAULT_SAMPLES_DIR = REPO_ROOT / "04-du-lieu" / "samples"
DEFAULT_GT_TS = REPO_ROOT / "04-du-lieu" / "sampleGroundTruth.ts"

BASE_VOWELS = frozenset("aeiouy")


def load_vocab(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if len(line) > 0]


def make_ort_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    return re.sub(r"\s+", " ", s).strip()


def base_letter_lower(ch: str) -> str:
    if ch in ("đ", "Đ"):
        return "d"
    nfd = unicodedata.normalize("NFD", ch)
    if not nfd:
        return ""
    return nfd[0].lower()


def is_vietnamese_vowel_or_d(ch: str) -> bool:
    if ch in ("đ", "Đ"):
        return True
    return base_letter_lower(ch) in BASE_VOWELS


def edit_distance(seq_a: list[Any] | str, seq_b: list[Any] | str) -> int:
    la, lb = len(seq_a), len(seq_b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = seq_a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


def align_chars_for_diacritics(gt: str, pred: str) -> tuple[int, int]:
    """
    Căn chỉnh ký tự (Levenshtein DP) giữa GT và Pred để tính Diacritic Error Rate:
      - Denominator: tổng số ký tự nguyên âm (a,e,i,o,u,y + dấu) hoặc đ/Đ trong GT.
      - Numerator  : số ký tự trong tập trên được căn với ký tự pred có cùng base_letter_lower
                     nhưng khác dấu (gt_ch.lower() != pred_ch.lower()).
    """
    n, m = len(gt), len(pred)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = float(i)
    for j in range(1, m + 1):
        dp[0][j] = float(j)

    for i in range(1, n + 1):
        gc = gt[i - 1]
        gb = base_letter_lower(gc)
        for j in range(1, m + 1):
            pc = pred[j - 1]
            if gc == pc:
                sub_cost = 0.0
            elif gb and gb == base_letter_lower(pc):
                # Slight tie-break preference for same base letter over arbitrary sub
                sub_cost = 0.99
            else:
                sub_cost = 1.0
            dp[i][j] = min(
                dp[i - 1][j] + 1.0,
                dp[i][j - 1] + 1.0,
                dp[i - 1][j - 1] + sub_cost,
            )

    # Backtrace
    i, j = n, m
    diacritic_errors = 0
    total_vowel_or_d = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            gc = gt[i - 1]
            pc = pred[j - 1]
            gb = base_letter_lower(gc)
            if gc == pc:
                sub_cost = 0.0
            elif gb and gb == base_letter_lower(pc):
                sub_cost = 0.99
            else:
                sub_cost = 1.0
            if abs(dp[i][j] - (dp[i - 1][j - 1] + sub_cost)) < 1e-6:
                if is_vietnamese_vowel_or_d(gc):
                    total_vowel_or_d += 1
                    if gb == base_letter_lower(pc) and gc.lower() != pc.lower():
                        diacritic_errors += 1
                i -= 1
                j -= 1
                continue
        if i > 0 and abs(dp[i][j] - (dp[i - 1][j] + 1.0)) < 1e-6:
            gc = gt[i - 1]
            if is_vietnamese_vowel_or_d(gc):
                total_vowel_or_d += 1
            i -= 1
        else:
            j -= 1

    return diacritic_errors, total_vowel_or_d


def compute_sample_metrics(gt_raw: str, pred_raw: str) -> dict[str, Any]:
    gt = normalize_text(gt_raw)
    pred = normalize_text(pred_raw)
    char_edits = edit_distance(gt, pred)
    gt_chars = len(gt)
    gt_words_list = gt.split()
    pred_words_list = pred.split()
    word_edits = edit_distance(gt_words_list, pred_words_list)
    gt_words = len(gt_words_list)
    dia_err, dia_tot = align_chars_for_diacritics(gt, pred)
    return {
        "gt": gt,
        "pred": pred,
        "char_edits": char_edits,
        "gt_chars": gt_chars,
        "cer_pct": round(100.0 * char_edits / max(1, gt_chars), 2),
        "word_edits": word_edits,
        "gt_words": gt_words,
        "wer_pct": round(100.0 * word_edits / max(1, gt_words), 2),
        "diacritic_errors": dia_err,
        "diacritic_total": dia_tot,
        "diacritic_err_pct": round(100.0 * dia_err / max(1, dia_tot), 2),
    }


def parse_verified_ground_truth(gt_ts_path: Path) -> list[dict[str, str]]:
    """Trích xuất VERIFIED_GROUND_TRUTH từ sampleGroundTruth.ts."""
    content = gt_ts_path.read_text(encoding="utf-8")
    m = re.search(
        r"export const VERIFIED_GROUND_TRUTH\s*:[^=]*=\s*\[(.*?)\n\];",
        content,
        flags=re.DOTALL,
    )
    if not m:
        raise RuntimeError(f"Không tìm thấy VERIFIED_GROUND_TRUTH trong {gt_ts_path}")
    block = m.group(1)

    # Split object blocks `{ ... }`
    items = []
    for obj_m in re.finditer(r"\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", block, flags=re.DOTALL):
        obj_txt = obj_m.group(1)
        id_m = re.search(r"\bid:\s*'([^']*)'", obj_txt)
        file_m = re.search(r"\bfile:\s*'([^']*)'", obj_txt)
        # Match single-quoted JS string allowing escaped \'
        text_m = re.search(r"\btext:\s*'((?:\\.|[^'\\])*)'", obj_txt)
        if id_m and file_m and text_m:
            raw_text = text_m.group(1)
            text = (
                raw_text.replace("\\'", "'")
                .replace('\\"', '"')
                .replace("\\n", "\n")
                .replace("\\\\", "\\")
            )
            items.append({
                "id": id_m.group(1),
                "file": file_m.group(1),
                "text": text,
            })
    return items


def has_sufficient_ink(img_bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if float(gray.max() - gray.min()) < 32.0:
        return False
    dark_ratio = float((gray < 175).mean())
    return dark_ratio >= 0.008


def detect_lines_det_v3(
    det_sess: ort.InferenceSession,
    img_bgr: np.ndarray,
    max_side: int = 1280,
    thresh: float = 0.3,
    box_thresh: float = 0.45,
    unclip_ratio: float = 1.6,
) -> list[tuple[int, int, int, int, float]]:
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
    prob = det_sess.run(None, {in_name: inp})[0][0, 0]
    prob = prob[:rh, :rw]

    bitmap = (prob > thresh).astype(np.uint8)
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes: list[list[float]] = []
    sx = w / float(rw)
    sy = h / float(rh)

    for cnt in contours:
        if len(cnt) < 4:
            continue
        pts = cnt.reshape(-1, 2)
        if cv2.contourArea(pts) < 6:
            continue
        x0, y0, bw, bh = cv2.boundingRect(pts)
        mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(mask, [pts - np.array([x0, y0])], 1)
        score = float(cv2.mean(prob[y0 : y0 + bh, x0 : x0 + bw], mask)[0])
        if score < box_thresh:
            continue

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
        if ew < 6 or eh < 6 or eh > 160 or eh > 3 * ew:
            continue
        raw_boxes.append([float(ex1), float(ey1), float(ex2), float(ey2), score])

    # Merge horizontally overlapping boxes on the same row
    changed = True
    while changed:
        changed = False
        for i in range(len(raw_boxes)):
            if changed:
                break
            a = raw_boxes[i]
            for j in range(i + 1, len(raw_boxes)):
                b = raw_boxes[j]
                y_ov = min(a[3], b[3]) - max(a[1], b[1])
                min_h = max(1.0, min(a[3] - a[1], b[3] - b[1]))
                max_h = max(a[3] - a[1], b[3] - b[1])
                if y_ov < min_h * 0.48 or max_h > min_h * 1.9:
                    continue
                x_ov = min(a[2], b[2]) - max(a[0], b[0])
                min_w = max(1.0, min(a[2] - a[0], b[2] - b[0]))
                if x_ov >= min_w * 0.25 or x_ov >= 2.0:
                    raw_boxes[i] = [
                        min(a[0], b[0]),
                        min(a[1], b[1]),
                        max(a[2], b[2]),
                        max(a[3], b[3]),
                        max(a[4], b[4]),
                    ]
                    raw_boxes.pop(j)
                    changed = True
                    break

    # Row-major reading order (matching localOcr.ts)
    raw_boxes.sort(key=lambda b: (b[1], b[0]))
    rows: list[dict[str, Any]] = []
    for b in raw_boxes:
        cy = 0.5 * (b[1] + b[3])
        bh = b[3] - b[1]
        placed = False
        for grp in reversed(rows[-4:]):
            if abs(grp["cy"] - cy) <= max(8.0, min(grp["h"], bh) * 0.55):
                grp["items"].append(b)
                placed = True
                break
        if not placed:
            rows.append({"cy": cy, "h": bh, "items": [b]})

    ordered: list[tuple[int, int, int, int, float]] = []
    for r in rows:
        r["items"].sort(key=lambda b: b[0])
        for b in r["items"]:
            x1, y1, x2, y2, sc = int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(b[4])
            if has_sufficient_ink(img_bgr, x1, y1, x2, y2):
                ordered.append((x1, y1, x2, y2, sc))
    return ordered


class OnnxCtcRecognizer:
    def __init__(
        self,
        onnx_path: Path,
        vocab: list[str],
        norm_mode: str = "auto",
        max_w: int = 0,
        threads: int = 4,
    ):
        self.sess = make_ort_session(onnx_path, threads=threads)
        self.vocab = vocab

        in_meta = self.sess.get_inputs()[0]
        out_meta = self.sess.get_outputs()[0]
        self.in_name = in_meta.name
        self.out_name = out_meta.name
        self.in_shape = in_meta.shape
        self.out_shape = out_meta.shape

        # Auto-read C, H from ONNX input shape [B, C, H, W]
        self.channels = int(self.in_shape[1]) if isinstance(self.in_shape[1], int) else 3
        self.height = int(self.in_shape[2]) if isinstance(self.in_shape[2], int) else 48

        if norm_mode == "auto":
            self.norm_mode = "zero_one" if (self.height == 32 and self.channels == 1) else "minus_one_one"
        else:
            self.norm_mode = norm_mode

        self.pad_mult = 4 if self.height == 32 else 8
        self.min_w = 32 if self.height == 32 else 48
        self.max_w = max_w if max_w > 0 else (1024 if self.height == 32 else 1280)

        # Detect output layout: [T, B, V] vs [B, T, V]
        sym0 = str(self.out_shape[0]).lower()
        sym1 = str(self.out_shape[1]).lower()
        self.batch_first_out = ("batch" in sym0 and "time" in sym1) or (
            isinstance(self.out_shape[0], int) and self.out_shape[0] == 1 and not isinstance(self.out_shape[1], int)
        )

    def preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        oh, ow = crop_bgr.shape[:2]
        nh = self.height
        raw_w = max(16, int(round((nh * ow) / max(1, oh))))
        draw_w = min(self.max_w, raw_w)
        nw = min(self.max_w, max(self.min_w, ((draw_w + self.pad_mult - 1) // self.pad_mult) * self.pad_mult))

        interp = cv2.INTER_AREA if (draw_w < ow or nh < oh) else cv2.INTER_CUBIC
        resized = cv2.resize(crop_bgr, (draw_w, nh), interpolation=interp)

        if self.channels == 1:
            if resized.ndim == 3:
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
                gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
            else:
                gray = resized.astype(np.float32) / 255.0
            if self.norm_mode == "minus_one_one":
                gray = (gray - 0.5) / 0.5
            canvas = np.ones((nh, nw), dtype=np.float32)  # pad 1.0 (white)
            canvas[:, :draw_w] = gray
            return canvas[None, None, :, :]
        else:
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            if self.norm_mode == "minus_one_one":
                rgb = (rgb - 0.5) / 0.5
            canvas = np.ones((nh, nw, 3), dtype=np.float32)  # pad 1.0 (white)
            canvas[:, :draw_w, :] = rgb
            return np.transpose(canvas, (2, 0, 1))[None, :, :, :]

    def ctc_greedy_decode(self, logits: np.ndarray) -> str:
        # logits: [T, V]
        ids = np.argmax(logits, axis=-1)
        chars: list[str] = []
        prev = 0
        vlen = len(self.vocab)
        for idx in ids.tolist():
            if idx != 0 and idx != prev and idx < vlen:
                ch = self.vocab[idx]
                if ch != "<blank>":
                    chars.append(ch)
            prev = idx
        return "".join(chars)

    def recognize_line(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        inp = self.preprocess(crop_bgr)
        t0 = time.perf_counter()
        out = self.sess.run([self.out_name], {self.in_name: inp})[0]
        ms = (time.perf_counter() - t0) * 1000.0
        if self.batch_first_out:
            logits = out[0]
        else:
            logits = out[:, 0, :]
        text = self.ctc_greedy_decode(logits)
        return text, ms

    def warmup(self, n: int = 3) -> None:
        dummy = np.full((self.height, 256, 3), 255, dtype=np.uint8)
        for _ in range(n):
            self.recognize_line(dummy)


def evaluate_samples(
    rec: OnnxCtcRecognizer,
    det_sess: ort.InferenceSession,
    samples_dir: Path,
    gt_ts_path: Path,
) -> dict[str, Any]:
    gt_items = parse_verified_ground_truth(gt_ts_path)
    results = []

    tot_ce = tot_gc = tot_we = tot_gw = tot_de = tot_dt = 0
    tot_rec_ms = 0.0
    tot_lines = 0

    for item in gt_items:
        img_path = samples_dir / item["file"]
        if not img_path.exists():
            continue
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        is_single_line = (w / max(1, h) >= 4.0) and (h <= 160)

        t_sample_0 = time.perf_counter()
        if is_single_line:
            pred_raw, rec_ms = rec.recognize_line(img_bgr)
            num_lines = 1
            sample_rec_ms = rec_ms
        else:
            boxes = detect_lines_det_v3(det_sess, img_bgr)
            if not boxes:
                boxes = [(0, 0, w, h, 1.0)]
            line_texts = []
            sample_rec_ms = 0.0
            for (x1, y1, x2, y2, _) in boxes:
                crop = img_bgr[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                lt, ms = rec.recognize_line(crop)
                sample_rec_ms += ms
                lt_norm = normalize_text(lt)
                if lt_norm:
                    line_texts.append(lt_norm)
            pred_raw = " ".join(line_texts)
            num_lines = max(1, len(boxes))

        total_sample_ms = (time.perf_counter() - t_sample_0) * 1000.0
        m = compute_sample_metrics(item["text"], pred_raw)
        m["id"] = item["id"]
        m["file"] = item["file"]
        m["single_line"] = is_single_line
        m["num_lines"] = num_lines
        m["rec_ms"] = round(sample_rec_ms, 2)
        m["ms_per_line"] = round(sample_rec_ms / max(1, num_lines), 2)
        m["total_ms"] = round(total_sample_ms, 2)
        results.append(m)

        tot_ce += m["char_edits"]
        tot_gc += m["gt_chars"]
        tot_we += m["word_edits"]
        tot_gw += m["gt_words"]
        tot_de += m["diacritic_errors"]
        tot_dt += m["diacritic_total"]
        tot_rec_ms += sample_rec_ms
        tot_lines += num_lines

    summary = {
        "num_samples": len(results),
        "total_lines": tot_lines,
        "cer_pct": round(100.0 * tot_ce / max(1, tot_gc), 2),
        "wer_pct": round(100.0 * tot_we / max(1, tot_gw), 2),
        "diacritic_err_pct": round(100.0 * tot_de / max(1, tot_dt), 2),
        "avg_ms_per_line": round(tot_rec_ms / max(1, tot_lines), 2),
        "counts": {
            "char_edits": tot_ce,
            "gt_chars": tot_gc,
            "word_edits": tot_we,
            "gt_words": tot_gw,
            "diacritic_errors": tot_de,
            "diacritic_total": tot_dt,
            "total_rec_ms": round(tot_rec_ms, 2),
        },
    }
    return {"summary": summary, "samples": results}


def evaluate_manifest(
    rec: OnnxCtcRecognizer,
    manifest_path: Path,
    max_samples: int = 300,
) -> dict[str, Any]:
    rows = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples > 0 and len(rows) >= max_samples:
                break

    tot_ce = tot_gc = tot_we = tot_gw = tot_de = tot_dt = 0
    tot_rec_ms = 0.0
    evaluated = 0
    worst = []

    for r in rows:
        raw_p = Path(r["image"])
        if raw_p.is_absolute():
            img_path = raw_p
        elif (manifest_path.parent / raw_p).exists():
            img_path = manifest_path.parent / raw_p
        elif raw_p.exists():
            img_path = raw_p
        else:
            img_path = REPO_ROOT / raw_p
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        pred_raw, rec_ms = rec.recognize_line(img_bgr)
        m = compute_sample_metrics(r["text"], pred_raw)
        tot_ce += m["char_edits"]
        tot_gc += m["gt_chars"]
        tot_we += m["word_edits"]
        tot_gw += m["gt_words"]
        tot_de += m["diacritic_errors"]
        tot_dt += m["diacritic_total"]
        tot_rec_ms += rec_ms
        evaluated += 1
        if m["char_edits"] > 0:
            worst.append({
                "image": str(img_path),
                "gt": m["gt"],
                "pred": m["pred"],
                "cer_pct": m["cer_pct"],
            })

    worst.sort(key=lambda x: -x["cer_pct"])
    summary = {
        "num_samples": evaluated,
        "total_lines": evaluated,
        "cer_pct": round(100.0 * tot_ce / max(1, tot_gc), 2),
        "wer_pct": round(100.0 * tot_we / max(1, tot_gw), 2),
        "diacritic_err_pct": round(100.0 * tot_de / max(1, tot_dt), 2),
        "avg_ms_per_line": round(tot_rec_ms / max(1, evaluated), 2),
        "counts": {
            "char_edits": tot_ce,
            "gt_chars": tot_gc,
            "word_edits": tot_we,
            "gt_words": tot_gw,
            "diacritic_errors": tot_de,
            "diacritic_total": tot_dt,
            "total_rec_ms": round(tot_rec_ms, 2),
        },
    }
    return {"summary": summary, "worst_samples": worst[:15]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CTC ONNX OCR model")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to recognition ONNX model")
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--det-onnx", type=Path, default=DEFAULT_DET_ONNX)
    parser.add_argument("--mode", choices=["samples", "manifest"], default="samples")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=300)
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument("--gt-ts", type=Path, default=DEFAULT_GT_TS)
    parser.add_argument("--norm", choices=["auto", "zero_one", "minus_one_one"], default="auto")
    parser.add_argument("--max-w", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    vocab = load_vocab(args.vocab)
    rec = OnnxCtcRecognizer(
        onnx_path=args.onnx,
        vocab=vocab,
        norm_mode=args.norm,
        max_w=args.max_w,
        threads=args.threads,
    )
    rec.warmup(args.warmup)

    meta = {
        "onnx": str(args.onnx),
        "mode": args.mode,
        "input_shape": [str(d) for d in rec.in_shape],
        "output_shape": [str(d) for d in rec.out_shape],
        "detected_channels": rec.channels,
        "detected_height": rec.height,
        "norm_mode": rec.norm_mode,
        "vocab_size": len(vocab),
    }

    if args.mode == "samples":
        det_sess = make_ort_session(args.det_onnx, threads=args.threads)
        res = evaluate_samples(rec, det_sess, args.samples_dir, args.gt_ts)
    else:
        if args.manifest is None:
            raise ValueError("--manifest là bắt buộc khi chạy --mode manifest")
        res = evaluate_manifest(rec, args.manifest, max_samples=args.max_samples)

    payload = {"meta": meta, **res}

    s = payload["summary"]
    print(
        f"[Eval ONNX] {args.onnx.name} | input=[B,{rec.channels},{rec.height},W] ({rec.norm_mode}) | mode={args.mode}\n"
        f"  Samples={s['num_samples']} Lines={s['total_lines']} | "
        f"CER={s['cer_pct']:.2f}% | WER={s['wer_pct']:.2f}% | "
        f"DiacriticErr={s['diacritic_err_pct']:.2f}% | Speed={s['avg_ms_per_line']:.2f} ms/line"
    )
    if args.mode == "samples":
        for item in payload["samples"]:
            print(
                f"  - {item['file']:22s} | lines={item['num_lines']:2d} | "
                f"CER={item['cer_pct']:6.2f}% WER={item['wer_pct']:6.2f}% "
                f"Dia={item['diacritic_err_pct']:6.2f}% | {item['ms_per_line']:5.1f} ms/line"
            )
            print(f"      GT  : {item['gt'][:100]}")
            print(f"      PRED: {item['pred'][:100]}")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
