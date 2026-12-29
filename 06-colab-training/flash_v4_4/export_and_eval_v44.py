#!/usr/bin/env python3
"""
Xuất Flash v4.4 checkpoint -> flash_v4.4_fp32.onnx + 05-models/flash_v4.4_int8.onnx (Selective INT8)
và benchmark đầy đủ trên 6 tập val + samples + ảnh vở ô ly thực tế.
"""

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
FLASH_V4_DIR = REPO_ROOT / "06-colab-training/flash_v4"
FLASH_V43_DIR = REPO_ROOT / "06-colab-training/flash_v4_3"
FLASH_V44_DIR = REPO_ROOT / "06-colab-training/flash_v4_4"
for p in (FLASH_V4_DIR, FLASH_V43_DIR, FLASH_V44_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dataset import Vocab
from model_v43 import FlashRepSVTRv43
from preprocess_v44 import preprocess_line_v44, preprocess_page_v44
from train import compute_metrics


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_models(ckpt_path: Path, out_fp32: Path, out_int8: Path):
    out_fp32.parent.mkdir(parents=True, exist_ok=True)
    out_int8.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    num_classes = ckpt.get("num_classes", 270)
    sd = ckpt.get("ema_state_dict") if "ema_state_dict" in ckpt else ckpt["model_state_dict"]
    has_sgm = any(k.startswith("sgm.") for k in sd.keys())

    model = FlashRepSVTRv43(num_classes=num_classes, use_sgm=has_sgm, drop_rate=0.0, attn_drop_rate=0.0)
    model.load_state_dict(sd, strict=True)
    model.strip_sgm_and_reparameterize()

    dummy = torch.randn(1, 3, 48, 320)
    torch.onnx.export(
        model,
        dummy,
        str(out_fp32),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch", 3: "width"}, "logits": {0: "time", 1: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(str(out_fp32))

    prep = out_fp32.with_name(out_fp32.stem + "_prep.onnx")
    quant_pre_process(str(out_fp32), str(prep), skip_symbolic_shape=False)
    m = onnx.load(str(prep))
    exclude = []
    for node in m.graph.node:
        if node.op_type == "Conv":
            g = 1
            for a in node.attribute:
                if a.name == "group":
                    g = a.i
            if g > 1 or "features.0" in node.name:
                exclude.append(node.name)
        elif "fc" in node.name.lower() or node.name == m.graph.node[-1].name:
            exclude.append(node.name)

    quantize_dynamic(str(prep), str(out_int8), weight_type=QuantType.QUInt8, per_channel=True, nodes_to_exclude=exclude)
    prep.unlink(missing_ok=True)
    print(f"[EXPORT v4.4] FP32={out_fp32.stat().st_size/1048576:.2f}MB | INT8={out_int8.stat().st_size/1048576:.2f}MB | sha256={sha256_file(out_int8)}", flush=True)


def eval_manifest(sess, vocab: Vocab, manifest: Path, max_samples: int = 300):
    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()][:max_samples]
    preds, refs = [], []
    in_name = sess.get_inputs()[0].name
    t0 = time.perf_counter()
    for r in rows:
        im = cv2.imread(r["image"], cv2.IMREAD_COLOR)
        if im is None:
            continue
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        chw = preprocess_line_v44(rgb, img_h=48, max_w=1024, pad_multiple=4)
        logits = sess.run(None, {in_name: chw[None, ...].astype(np.float32)})[0][:, 0, :]
        preds.append(vocab.decode_ctc_greedy(logits.argmax(axis=-1).tolist()))
        refs.append(r["text"])
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(preds))
    m = compute_metrics(preds, refs)
    m["ms"] = round(ms, 2)
    return m


def main():
    ckpt = Path("/home/antigravity/flash_v4_train/runs/flash_v4_4/checkpoint_best.pt")
    out_fp32 = Path("/home/antigravity/flash_v4_train/export/flash_v4.4_fp32.onnx")
    out_int8 = REPO_ROOT / "05-models/flash_v4.4_int8.onnx"
    vocab_src = REPO_ROOT / "05-models/flash_v4.3_vocab.txt"
    vocab_dst = REPO_ROOT / "05-models/flash_v4.4_vocab.txt"
    cfg_dst = REPO_ROOT / "05-models/flash_v4.4_config.json"

    export_models(ckpt, out_fp32, out_int8)
    shutil.copy2(vocab_src, vocab_dst)

    cfg = {
        "version": "4.4",
        "arch": "FlashRepSVTRv44",
        "input_height": 48,
        "stride_w": 4,
        "max_width": 1536,
        "num_classes": 270,
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "onnx_file": "flash_v4.4_int8.onnx",
        "vocab_file": "flash_v4.4_vocab.txt",
        "sha256": sha256_file(out_int8),
        "size_bytes": out_int8.stat().st_size,
        "preprocessing": "v4.4 (2D bg-div + RGB notebook grid removal + 1px dot cleanup + gamma 2.4 + soft PDF watermark fade + INTER_AREA H=48)",
    }
    cfg_dst.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(out_int8), sess_options=opts, providers=["CPUExecutionProvider"])
    vocab = Vocab(vocab_dst)

    suites = [
        ("toan11", Path("/home/antigravity/flash_v4_train/dataset/toan11/val_toan11.jsonl"), 300),
        ("synth", Path("/home/antigravity/flash_v4_train/dataset/synth/val_synth.jsonl"), 200),
        ("math", Path("/home/antigravity/flash_v4_train/dataset_v42/synth_v2/val_synth_v2.jsonl"), 200),
        ("viethtr", Path("/home/antigravity/flash_v4_train/dataset/viethtr/val_viethtr.jsonl"), 200),
        ("vnondb", Path("/home/antigravity/flash_v4_train/dataset_v42/vnondb/val_vnondb.jsonl"), 200),
        ("uit", Path("/home/antigravity/flash_v4_train/dataset_v42/uit_hwdb/val_uit.jsonl"), 200),
    ]
    report = {}
    for name, mp, lim in suites:
        if not mp.exists():
            continue
        res = eval_manifest(sess, vocab, mp, max_samples=lim)
        report[name] = res
        print(f"  [{name:8s}] CER={res['cer']:5.2f}% | WER={res['wer']:6.2f}% | Dia={res.get('dia_err',0):5.2f}% | {res['ms']} ms/line", flush=True)

    # Test on real grid-paper notebook photo with preprocess_page_v44
    grid_img_p = Path("/home/antigravity/upload/262c8e1d-9dda-429a-9202-f4598e3cd1d3/20261227_094422-3xwn0y.jpg")
    if grid_img_p.exists():
        det_sess = ort.InferenceSession(str(REPO_ROOT / "05-models/det_v3.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        rgb = cv2.cvtColor(cv2.imread(str(grid_img_p)), cv2.COLOR_BGR2RGB)
        clean, meta = preprocess_page_v44(rgb, return_meta=True)
        h, w = clean.shape[:2]
        sc = min(1280 / max(h, w), 1.0)
        nw = max(32, int(round(w * sc / 32) * 32))
        nh = max(32, int(round(h * sc / 32) * 32))
        rs = cv2.resize(clean, (nw, nh))
        x = (rs.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        prob = det_sess.run(None, {det_sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0]
        n, labels, stats, _ = cv2.connectedComponentsWithStats((prob > 0.3).astype(np.uint8), connectivity=8)
        boxes = []
        for i in range(1, n):
            bx, by, bw, bh, cnt = stats[i]
            if cnt < 8:
                continue
            if float(prob[by : by + bh, bx : bx + bw][labels[by : by + bh, bx : bx + bw] == i].mean()) < 0.45:
                continue
            d = cnt * 1.65 / max(4, 2 * (bw + bh))
            dx, dy = d * 1.15, min(d * 0.78, bh * 0.24)
            x0, y0 = max(0, int((bx - dx) * w / nw) - 3), max(0, int((by - dy) * h / nh) - 2)
            x1, y1 = min(w, int((bx + bw + dx) * w / nw) + 3), min(h, int((by + bh + dy) * h / nh) + 2)
            if x1 - x0 >= 6 and y1 - y0 >= 6:
                boxes.append((y0, x0, x1, y1))
        boxes.sort()
        print(f"\n=== REAL NOTEBOOK PHOTO (v4.4 INT8 + preprocess_v44: {len(boxes)} lines) ===", flush=True)
        lines_out = []
        for (y0, x0, x1, y1) in boxes:
            chw = preprocess_line_v44(clean[y0:y1, x0:x1], img_h=48, max_w=1536, pad_multiple=4)
            logits = sess.run(None, {sess.get_inputs()[0].name: chw[None, ...].astype(np.float32)})[0][:, 0, :]
            txt = vocab.decode_ctc_greedy(logits.argmax(axis=-1).tolist()).strip()
            if txt:
                lines_out.append(txt)
                print(" ", txt, flush=True)
        report["real_notebook_lines"] = lines_out

    Path("/home/antigravity/flash_v4_train/eval_v44_int8_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
