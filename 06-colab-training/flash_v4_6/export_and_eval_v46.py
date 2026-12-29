#!/usr/bin/env python3
"""
Xuất Flash v4.6 (chưng cất từ LightOnOCR-3-4B + PaddleOCR-VL-1.8) -> 05-models/flash_v4.6_int8.onnx
và chấm đối chiếu đầy đủ trên 6 tập chuẩn + kiểm chứng kết hợp với FlashClean-Tiny (347 KB) trên ảnh vở ô ly thật.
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
for sub in ("flash_v4", "flash_v4_2", "flash_v4_3", "flash_v4_4"):
    p = REPO_ROOT / "06-colab-training" / sub
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ctc_beam_decoder import VietnameseDistilledLM, ctc_prefix_beam_search
from dataset import Vocab
from model_v43 import FlashRepSVTRv43
from preprocess_v44 import preprocess_line_v44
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
        model, dummy, str(out_fp32), export_params=True, opset_version=17, do_constant_folding=True,
        input_names=["image"], output_names=["logits"],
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
    print(f"[EXPORT v4.6] FP32={out_fp32.stat().st_size/1048576:.2f}MB | INT8={out_int8.stat().st_size/1048576:.2f}MB | sha256={sha256_file(out_int8)}", flush=True)


def eval_manifest(sess, vocab: Vocab, manifest: Path, max_samples: int = 200):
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
    ckpt = Path("/home/antigravity/flash_v4_train/runs/flash_v4_6/checkpoint_best.pt")
    out_fp32 = Path("/home/antigravity/flash_v4_train/export/flash_v4.6_fp32.onnx")
    out_int8 = REPO_ROOT / "05-models/flash_v4.6_int8.onnx"
    vocab_src = REPO_ROOT / "05-models/flash_v4.5_vocab.txt"
    vocab_dst = REPO_ROOT / "05-models/flash_v4.6_vocab.txt"
    cfg_dst = REPO_ROOT / "05-models/flash_v4.6_config.json"

    export_models(ckpt, out_fp32, out_int8)
    shutil.copy2(vocab_src, vocab_dst)

    clean_onnx = REPO_ROOT / "05-models/flash_clean_int8.onnx"
    uvdoc_onnx = REPO_ROOT / "05-models/uvdoc_int8.onnx"
    cfg = {
        "version": "4.6",
        "arch": "FlashRepSVTRv46",
        "distilled_from": ["LightOnOCR-3-4B", "PaddleOCR-VL-1.8"],
        "input_height": 48,
        "stride_w": 4,
        "max_width": 1536,
        "num_classes": 270,
        "onnx_file": "flash_v4.6_int8.onnx",
        "vocab_file": "flash_v4.6_vocab.txt",
        "sha256": sha256_file(out_int8),
        "size_bytes": out_int8.stat().st_size,
        "flash_clean_int8": {"file": "flash_clean_int8.onnx", "sha256": sha256_file(clean_onnx), "size_bytes": clean_onnx.stat().st_size},
        "uvdoc_int8": {"file": "uvdoc_int8.onnx", "sha256": sha256_file(uvdoc_onnx), "size_bytes": uvdoc_onnx.stat().st_size},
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

    # Test FlashClean-Tiny + Flash v4.6 + BeamLM trực tiếp trên 5 dòng ảnh vở ô ly thật
    clean_sess = ort.InferenceSession(str(clean_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    lm = VietnameseDistilledLM()
    grid_im = cv2.cvtColor(cv2.imread("/home/antigravity/upload/262c8e1d-9dda-429a-9202-f4598e3cd1d3/20261227_094422-3xwn0y.jpg"), cv2.COLOR_BGR2RGB)
    crops = [(325, 375, 160, 740), (365, 415, 160, 740), (405, 455, 160, 740), (445, 495, 160, 740), (485, 535, 160, 740)]
    print("\n=== REAL NOTEBOOK LINES (FlashClean-Tiny 347KB + Flash v4.6 + BeamLM) ===", flush=True)
    for (y0, y1, x0, x1) in crops:
        c = grid_im[y0:y1, x0:x1]
        tw = int(round(48 * c.shape[1] / c.shape[0] / 4) * 4)
        rs = cv2.resize(c, (tw, 48), interpolation=cv2.INTER_AREA)
        cleaned = np.clip(clean_sess.run(None, {"image": (rs.astype(np.float32).transpose(2, 0, 1) / 255.0)[None]})[0][0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
        chw = ((cleaned.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)
        logits = sess.run(None, {sess.get_inputs()[0].name: chw[None].astype(np.float32)})[0][:, 0, :]
        txt, _ = ctc_prefix_beam_search(logits, vocab.tokens, lm=lm, beam_width=6, top_k=5, lm_weight=0.35)
        print(" ", txt, flush=True)

    Path("/home/antigravity/flash_v4_train/eval_v46_int8_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
