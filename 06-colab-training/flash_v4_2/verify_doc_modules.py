#!/usr/bin/env python3
"""
Giai đoạn 2 (Flash OCR v4.2 Document Engine):
Kiểm thử trên CPU 4 module Document ONNX trong /home/antigravity/flash_v4_train/doc_models/:
  1. Line Detector v6: PaddlePaddle/PP-OCRv6_tiny_det_onnx (so với 05-models/det_v3.onnx)
  2. Layout Analysis: PaddlePaddle/PP-DocLayoutV4_onnx
  3. Table Structure: PaddlePaddle/SLANet_plus_onnx
  4. Formula 2D -> LaTeX: strangelab/pix2text-mfr-1.5-onnx-cache

Xuất báo cáo JSON kỹ thuật ra /home/antigravity/flash_v4_train/doc_models/verify_report.json.
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper
import yaml
from shapely.geometry import Polygon

ort.set_default_logger_severity(3)

REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
DOC_MODELS_DIR = Path("/home/antigravity/flash_v4_train/doc_models")
TOAN11_DIR = Path("/home/antigravity/flash_v4_train/data/toan11_png/input_toan11_all")
SAMPLES_DIR = REPO_ROOT / "04-du-lieu" / "samples"
DEFAULT_REPORT_PATH = DOC_MODELS_DIR / "verify_report.json"


def make_ort_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def inspect_onnx_io(path: Path, sess: ort.InferenceSession) -> dict[str, Any]:
    size_bytes = path.stat().st_size
    return {
        "file": str(path),
        "file_name": path.name,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
        "inputs": [
            {"name": i.name, "shape": [str(d) for d in i.shape], "type": i.type}
            for i in sess.get_inputs()
        ],
        "outputs": [
            {"name": o.name, "shape": [str(d) for d in o.shape], "type": o.type}
            for o in sess.get_outputs()
        ],
    }


def db_detect_lines(
    det_sess: ort.InferenceSession,
    img_bgr: np.ndarray,
    max_side: int = 1280,
    thresh: float = 0.3,
    box_thresh: float = 0.5,
    unclip_ratio: float = 1.6,
    pad_value: float = 1.0,
) -> tuple[list[dict[str, Any]], float, float]:
    t_total0 = time.perf_counter()
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    rw = max(32, int(round(w * scale)))
    rh = max(32, int(round(h * scale)))
    pw = max(32, ((rw + 31) // 32) * 32)
    ph = max(32, ((rh + 31) // 32) * 32)

    resized = cv2.resize(img_bgr, (rw, rh), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    canvas = np.full((ph, pw, 3), pad_value, dtype=np.float32)
    canvas[:rh, :rw] = rgb

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (canvas - mean) / std
    inp = np.transpose(norm, (2, 0, 1))[None, ...]

    in_name = det_sess.get_inputs()[0].name
    t_ort0 = time.perf_counter()
    prob = det_sess.run(None, {in_name: inp})[0][0, 0]
    ort_ms = (time.perf_counter() - t_ort0) * 1000.0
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
        if ew < 20 or eh < 12 or eh > 160:
            continue
        boxes.append({"bbox": [ex1, ey1, ex2, ey2], "score": round(score, 4)})

    boxes.sort(key=lambda b: (b["bbox"][1] // 14, b["bbox"][0]))
    total_ms = (time.perf_counter() - t_total0) * 1000.0
    return boxes, ort_ms, total_ms


def run_layout_v4(
    sess: ort.InferenceSession,
    labels: list[str],
    img_bgr: np.ndarray,
    score_thresh: float = 0.4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    h, w = img_bgr.shape[:2]
    resized = cv2.resize(img_bgr, (800, 800), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = np.transpose(rgb, (2, 0, 1))[None, ...]
    im_shape = np.array([[800.0, 800.0]], dtype=np.float32)
    scale_factor = np.array([[800.0 / h, 800.0 / w]], dtype=np.float32)

    t_ort0 = time.perf_counter()
    outs = sess.run(None, {"im_shape": im_shape, "image": inp, "scale_factor": scale_factor})
    ort_ms = (time.perf_counter() - t_ort0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    raw_boxes = outs[0]
    deform = [round(float(v), 4) for v in outs[5][0]] if len(outs) > 5 and len(outs[5]) > 0 else []

    regions = []
    class_counts: dict[str, int] = {}
    for row in raw_boxes:
        cid = int(row[0])
        score = float(row[1])
        if score < score_thresh:
            continue
        cls_name = labels[cid] if 0 <= cid < len(labels) else f"class_{cid}"
        xs = row[2::2]
        ys = row[3::2]
        bbox = [
            round(float(max(0.0, xs.min())), 1),
            round(float(max(0.0, ys.min())), 1),
            round(float(min(float(w), xs.max())), 1),
            round(float(min(float(h), ys.max())), 1),
        ]
        regions.append({"class": cls_name, "score": round(score, 4), "bbox": bbox})
        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

    return {
        "image_shape": [h, w],
        "ort_ms": round(ort_ms, 2),
        "total_ms": round(total_ms, 2),
        "num_regions": len(regions),
        "class_counts": class_counts,
        "deformation": deform,
        "regions": regions,
    }


def build_slanet_vocab(yml_path: Path) -> list[str]:
    with open(yml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d = list(cfg["PostProcess"]["character_dict"])
    if cfg["PostProcess"].get("merge_no_span_structure", False):
        if "<td></td>" not in d:
            d.append("<td></td>")
        if "<td>" in d:
            d.remove("<td>")
    return ["<sos>"] + d + ["<eos>"]


def run_slanet_plus(
    sess: ort.InferenceSession,
    vocab: list[str],
    crop_bgr: np.ndarray,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    h, w = crop_bgr.shape[:2]
    scale = 488.0 / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    res = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (res - mean) / std
    pad = np.zeros((488, 488, 3), dtype=np.float32)
    pad[:nh, :nw] = norm
    inp = np.transpose(pad, (2, 0, 1))[None, ...]

    t_ort0 = time.perf_counter()
    loc_preds, struct_probs = sess.run(None, {"x": inp})
    ort_ms = (time.perf_counter() - t_ort0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    ids = np.argmax(struct_probs[0], axis=-1).tolist()
    eos_id = len(vocab) - 1
    tokens = []
    cell_bboxes = []
    for step, idx in enumerate(ids):
        if idx == eos_id:
            break
        if 0 < idx < eos_id:
            tok = vocab[idx]
            tokens.append(tok)
            if tok in ("<td></td>", "<td>", "<td"):
                coords = (loc_preds[0, step] * (488.0 / scale)).reshape(4, 2)
                cell_bboxes.append([
                    round(float(max(0.0, coords[:, 0].min())), 1),
                    round(float(max(0.0, coords[:, 1].min())), 1),
                    round(float(min(float(w), coords[:, 0].max())), 1),
                    round(float(min(float(h), coords[:, 1].max())), 1),
                ])

    return {
        "crop_shape": [h, w],
        "ort_ms": round(ort_ms, 2),
        "total_ms": round(total_ms, 2),
        "html_structure": "".join(tokens),
        "num_rows": tokens.count("<tr>"),
        "num_cells": len(cell_bboxes),
        "sample_cells": cell_bboxes[:6],
    }


def gpt2_bytes_to_unicode() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def decode_bytelevel_tokens(token_ids: list[int], tokenizer_json: Path) -> str:
    with open(tokenizer_json, "r", encoding="utf-8") as f:
        tj = json.load(f)
    id2tok = {v: k for k, v in tj["model"]["vocab"].items()}
    special_ids = set()
    for t in tj.get("added_tokens", []):
        id2tok[t["id"]] = t["content"]
        if t.get("special", False):
            special_ids.add(t["id"])

    char_to_byte = gpt2_bytes_to_unicode()
    raw_str = "".join(id2tok.get(tid, "") for tid in token_ids if tid not in special_ids)
    byte_arr = bytearray(char_to_byte[ch] for ch in raw_str if ch in char_to_byte)
    return byte_arr.decode("utf-8", errors="replace").strip()


def run_pix2text_mfr(
    enc_sess: ort.InferenceSession,
    dec_sess: ort.InferenceSession,
    tokenizer_json: Path,
    crop_bgr: np.ndarray,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    h, w = crop_bgr.shape[:2]
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    norm = (resized - 0.5) / 0.5
    enc_inp = np.transpose(norm, (2, 0, 1))[None, ...]

    t_enc0 = time.perf_counter()
    hidden = enc_sess.run(None, {"pixel_values": enc_inp})[0]
    enc_ms = (time.perf_counter() - t_enc0) * 1000.0

    past: dict[str, np.ndarray] = {}
    for layer in range(6):
        past[f"past_key_values.{layer}.decoder.key"] = np.zeros((1, 8, 0, 32), dtype=np.float32)
        past[f"past_key_values.{layer}.decoder.value"] = np.zeros((1, 8, 0, 32), dtype=np.float32)
        past[f"past_key_values.{layer}.encoder.key"] = np.zeros((1, 8, 0, 32), dtype=np.float32)
        past[f"past_key_values.{layer}.encoder.value"] = np.zeros((1, 8, 0, 32), dtype=np.float32)

    dec_out_names = [o.name for o in dec_sess.get_outputs()][1:]
    tok_ids = [1]  # decoder_start_token_id = 1

    t_dec0 = time.perf_counter()
    for step in range(max_new_tokens):
        feed = {
            "input_ids": np.array([[tok_ids[-1]]], dtype=np.int64),
            "encoder_hidden_states": hidden,
            "use_cache_branch": np.array([step > 0], dtype=bool),
            **past,
        }
        outs = dec_sess.run(None, feed)
        next_id = int(np.argmax(outs[0][0, -1]))
        if next_id == 2:  # eos_token_id = 2
            break
        tok_ids.append(next_id)
        for name, val in zip(dec_out_names, outs[1:]):
            pkey = name.replace("present.", "past_key_values.")
            if step == 0 or ".decoder." in pkey:
                past[pkey] = val
    dec_ms = (time.perf_counter() - t_dec0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    latex = decode_bytelevel_tokens(tok_ids, tokenizer_json)
    return {
        "crop_shape": [h, w],
        "enc_ms": round(enc_ms, 2),
        "dec_ms": round(dec_ms, 2),
        "total_ms": round(total_ms, 2),
        "num_tokens": len(tok_ids) - 1,
        "latex": latex,
    }


def main():
    parser = argparse.ArgumentParser(description="Verify 4 Document ONNX modules for Flash OCR v4.2")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3, help="Benchmark runs after 1 warmup")
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    report: dict[str, Any] = {
        "threads": args.threads,
        "ort_version": ort.__version__,
        "providers": ["CPUExecutionProvider"],
        "modules": {},
    }

    # -------------------------------------------------------------------------
    # 1. Line Detector: det_v3.onnx vs PP-OCRv6_tiny_det_onnx
    # -------------------------------------------------------------------------
    print("\n=== [1] LINE DETECTOR: det_v3.onnx vs PP-OCRv6_tiny_det_onnx ===")
    det_v3_path = REPO_ROOT / "05-models" / "det_v3.onnx"
    det_v6_dir = DOC_MODELS_DIR / "pp_ocrv6_tiny_det"
    det_v6_path = det_v6_dir / "inference.onnx"
    with open(det_v6_dir / "inference.yml", "r", encoding="utf-8") as f:
        det_v6_cfg = yaml.safe_load(f)
    v6_post = det_v6_cfg.get("PostProcess", {})

    det_v3_sess = make_ort_session(det_v3_path, args.threads)
    det_v6_sess = make_ort_session(det_v6_path, args.threads)

    det_v3_info = inspect_onnx_io(det_v3_path, det_v3_sess)
    det_v6_info = inspect_onnx_io(det_v6_path, det_v6_sess)
    print(f"det_v3      : {det_v3_info['file_name']} ({det_v3_info['size_mb']} MB) | in={det_v3_info['inputs']} | out={det_v3_info['outputs']}")
    print(f"PP-OCRv6_det: {det_v6_info['file_name']} ({det_v6_info['size_mb']} MB) | in={det_v6_info['inputs']} | out={det_v6_info['outputs']}")

    det_samples = [
        ("vietocr_sample.png", SAMPLES_DIR / "vietocr_sample.png"),
        ("0536.png", TOAN11_DIR / "0536.png"),
    ]
    det_bench = {}
    for label, img_path in det_samples:
        img = cv2.imread(str(img_path))
        assert img is not None, f"Missing {img_path}"

        # Warmup
        db_detect_lines(det_v3_sess, img, thresh=0.3, box_thresh=0.5, unclip_ratio=1.6)
        db_detect_lines(
            det_v6_sess,
            img,
            thresh=float(v6_post.get("thresh", 0.2)),
            box_thresh=float(v6_post.get("box_thresh", 0.4)),
            unclip_ratio=float(v6_post.get("unclip_ratio", 1.4)),
        )

        v3_ort, v3_tot, v3_boxes = [], [], []
        v6_ort, v6_tot, v6_boxes = [], [], []
        for _ in range(args.runs):
            b3, o3, t3 = db_detect_lines(det_v3_sess, img, thresh=0.3, box_thresh=0.5, unclip_ratio=1.6)
            v3_boxes = b3
            v3_ort.append(o3)
            v3_tot.append(t3)

            b6, o6, t6 = db_detect_lines(
                det_v6_sess,
                img,
                thresh=float(v6_post.get("thresh", 0.2)),
                box_thresh=float(v6_post.get("box_thresh", 0.4)),
                unclip_ratio=float(v6_post.get("unclip_ratio", 1.4)),
            )
            v6_boxes = b6
            v6_ort.append(o6)
            v6_tot.append(t6)

        res_item = {
            "image_shape": list(img.shape[:2]),
            "det_v3": {
                "num_boxes": len(v3_boxes),
                "ort_ms": round(float(np.mean(v3_ort)), 2),
                "total_ms": round(float(np.mean(v3_tot)), 2),
            },
            "pp_ocrv6_tiny_det": {
                "num_boxes": len(v6_boxes),
                "ort_ms": round(float(np.mean(v6_ort)), 2),
                "total_ms": round(float(np.mean(v6_tot)), 2),
            },
        }
        det_bench[label] = res_item
        print(
            f"  [{label} {img.shape[1]}x{img.shape[0]}] "
            f"det_v3: {res_item['det_v3']['num_boxes']} boxes, ort={res_item['det_v3']['ort_ms']} ms, total={res_item['det_v3']['total_ms']} ms | "
            f"PP-OCRv6_det: {res_item['pp_ocrv6_tiny_det']['num_boxes']} boxes, ort={res_item['pp_ocrv6_tiny_det']['ort_ms']} ms, total={res_item['pp_ocrv6_tiny_det']['total_ms']} ms"
        )

    report["modules"]["line_detector_v6"] = {
        "repo": "PaddlePaddle/PP-OCRv6_tiny_det_onnx",
        "baseline_repo": "05-models/det_v3.onnx",
        "status": "OK",
        "model_info": det_v6_info,
        "baseline_info": det_v3_info,
        "postprocess_yml": v6_post,
        "benchmarks": det_bench,
    }

    # -------------------------------------------------------------------------
    # 2. Layout Analysis: PaddlePaddle/PP-DocLayoutV4_onnx
    # -------------------------------------------------------------------------
    print("\n=== [2] LAYOUT ANALYSIS: PaddlePaddle/PP-DocLayoutV4_onnx ===")
    layout_dir = DOC_MODELS_DIR / "pp_doclayout_v4"
    layout_path = layout_dir / "inference.onnx"
    with open(layout_dir / "inference.yml", "r", encoding="utf-8") as f:
        layout_cfg = yaml.safe_load(f)
    layout_labels = layout_cfg["label_list"]

    layout_sess = make_ort_session(layout_path, args.threads)
    layout_info = inspect_onnx_io(layout_path, layout_sess)
    print(f"PP-DocLayoutV4: {layout_info['file_name']} ({layout_info['size_mb']} MB)")
    print(f"  Inputs : {layout_info['inputs']}")
    print(f"  Outputs: {layout_info['outputs']}")
    print(f"  Labels ({len(layout_labels)}): {layout_labels}")

    layout_results = {}
    for label, img_path in [("0545.png", TOAN11_DIR / "0545.png"), ("0554.png", TOAN11_DIR / "0554.png")]:
        img = cv2.imread(str(img_path))
        assert img is not None, f"Missing {img_path}"
        run_layout_v4(layout_sess, layout_labels, img)  # warmup
        ort_times, tot_times = [], []
        last_res = None
        for _ in range(args.runs):
            last_res = run_layout_v4(layout_sess, layout_labels, img, score_thresh=0.4)
            ort_times.append(last_res["ort_ms"])
            tot_times.append(last_res["total_ms"])
        last_res["ort_ms"] = round(float(np.mean(ort_times)), 2)
        last_res["total_ms"] = round(float(np.mean(tot_times)), 2)
        layout_results[label] = last_res
        print(f"  [{label}] ort={last_res['ort_ms']} ms, total={last_res['total_ms']} ms, regions={last_res['num_regions']}, counts={last_res['class_counts']}")
        for idx, reg in enumerate(last_res["regions"]):
            print(f"    #{idx+1:02d} {reg['class']:16s} score={reg['score']:.4f} bbox={reg['bbox']}")

    report["modules"]["layout_analysis"] = {
        "repo": "PaddlePaddle/PP-DocLayoutV4_onnx",
        "status": "OK",
        "model_info": layout_info,
        "labels": layout_labels,
        "results": layout_results,
    }

    # -------------------------------------------------------------------------
    # 3. Table Structure: PaddlePaddle/SLANet_plus_onnx
    # -------------------------------------------------------------------------
    print("\n=== [3] TABLE STRUCTURE: PaddlePaddle/SLANet_plus_onnx ===")
    table_dir = DOC_MODELS_DIR / "slanet_plus"
    table_path = table_dir / "inference.onnx"
    table_yml = table_dir / "inference.yml"
    table_vocab = build_slanet_vocab(table_yml)
    table_sess = make_ort_session(table_path, args.threads)
    table_info = inspect_onnx_io(table_path, table_sess)
    print(f"SLANet_plus: {table_info['file_name']} ({table_info['size_mb']} MB) | vocab={len(table_vocab)}")
    print(f"  Inputs : {table_info['inputs']}")
    print(f"  Outputs: {table_info['outputs']}")

    img_0554 = cv2.imread(str(TOAN11_DIR / "0554.png"))
    tbl_regs = [r for r in layout_results["0554.png"]["regions"] if r["class"] == "table"]
    assert tbl_regs, "No table region found in 0554.png"
    x1, y1, x2, y2 = [int(round(v)) for v in tbl_regs[0]["bbox"]]
    tbl_crop = img_0554[max(0, y1 - 2) : y2 + 2, max(0, x1 - 2) : x2 + 2]

    run_slanet_plus(table_sess, table_vocab, tbl_crop)  # warmup
    ort_times, tot_times = [], []
    tbl_res = None
    for _ in range(args.runs):
        tbl_res = run_slanet_plus(table_sess, table_vocab, tbl_crop)
        ort_times.append(tbl_res["ort_ms"])
        tot_times.append(tbl_res["total_ms"])
    tbl_res["ort_ms"] = round(float(np.mean(ort_times)), 2)
    tbl_res["total_ms"] = round(float(np.mean(tot_times)), 2)
    print(f"  [0554.png table crop {tbl_crop.shape[1]}x{tbl_crop.shape[0]}] ort={tbl_res['ort_ms']} ms, total={tbl_res['total_ms']} ms")
    print(f"    rows={tbl_res['num_rows']}, cells={tbl_res['num_cells']}, html={tbl_res['html_structure']}")

    report["modules"]["table_structure"] = {
        "repo": "PaddlePaddle/SLANet_plus_onnx",
        "status": "OK",
        "model_info": table_info,
        "vocab_size": len(table_vocab),
        "sample_0554_table": tbl_res,
    }

    # -------------------------------------------------------------------------
    # 4. Formula 2D -> LaTeX: strangelab/pix2text-mfr-1.5-onnx-cache
    # -------------------------------------------------------------------------
    print("\n=== [4] FORMULA 2D -> LATEX: strangelab/pix2text-mfr-1.5-onnx-cache ===")
    mfr_dir = DOC_MODELS_DIR / "pix2text_mfr_1_5"
    enc_path = mfr_dir / "encoder_model.onnx"
    dec_path = mfr_dir / "decoder_model_merged.onnx"
    tok_path = mfr_dir / "tokenizer.json"

    enc_sess = make_ort_session(enc_path, args.threads)
    dec_sess = make_ort_session(dec_path, args.threads)
    enc_info = inspect_onnx_io(enc_path, enc_sess)
    dec_info = inspect_onnx_io(dec_path, dec_sess)
    tok_mb = round(tok_path.stat().st_size / (1024.0 * 1024.0), 3)
    total_mfr_mb = round(enc_info["size_mb"] + dec_info["size_mb"] + tok_mb, 3)

    print(f"pix2text-mfr-1.5 total: {total_mfr_mb} MB (encoder={enc_info['size_mb']} MB, decoder={dec_info['size_mb']} MB, tokenizer={tok_mb} MB)")
    print(f"  Encoder in/out: {enc_info['inputs']} -> {enc_info['outputs']}")
    print(f"  Decoder in({len(dec_info['inputs'])})/out({len(dec_info['outputs'])}): input_ids, encoder_hidden_states, 24x past_key_values, use_cache_branch -> logits, 24x present")

    fml_regs = [r for r in layout_results["0554.png"]["regions"] if r["class"] == "display_formula"]
    assert fml_regs, "No display_formula region found in 0554.png"
    fx1, fy1, fx2, fy2 = [int(round(v)) for v in fml_regs[0]["bbox"]]
    fml_crop = img_0554[max(0, fy1 - 5) : fy2 + 5, max(0, fx1 - 5) : fx2 + 5]

    run_pix2text_mfr(enc_sess, dec_sess, tok_path, fml_crop)  # warmup
    enc_t, dec_t, tot_t = [], [], []
    mfr_res = None
    for _ in range(args.runs):
        mfr_res = run_pix2text_mfr(enc_sess, dec_sess, tok_path, fml_crop)
        enc_t.append(mfr_res["enc_ms"])
        dec_t.append(mfr_res["dec_ms"])
        tot_t.append(mfr_res["total_ms"])
    mfr_res["enc_ms"] = round(float(np.mean(enc_t)), 2)
    mfr_res["dec_ms"] = round(float(np.mean(dec_t)), 2)
    mfr_res["total_ms"] = round(float(np.mean(tot_t)), 2)
    print(f"  [0554.png display_formula {fml_crop.shape[1]}x{fml_crop.shape[0]}] enc={mfr_res['enc_ms']} ms, dec={mfr_res['dec_ms']} ms, total={mfr_res['total_ms']} ms, tokens={mfr_res['num_tokens']}")
    print(f"    LaTeX: {mfr_res['latex']}")

    report["modules"]["formula_2d_latex"] = {
        "repo": "strangelab/pix2text-mfr-1.5-onnx-cache",
        "status": "OK",
        "total_size_mb": total_mfr_mb,
        "tokenizer_size_mb": tok_mb,
        "encoder_info": enc_info,
        "decoder_info": dec_info,
        "sample_0554_display_formula": mfr_res,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved verification report -> {args.out}")


if __name__ == "__main__":
    main()
