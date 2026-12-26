#!/usr/bin/env python3
"""
Xuất Flash v4.3 checkpoint -> flash_v4.3_fp32.onnx (T=W/4, bỏ SGM, reparameterize)
-> flash_v4.3_int8.onnx (Selective INT8 Per-Channel) và chạy benchmark đầy đủ trên 7 tập
(có Stroke Enhancement + Auto-Trim giống lúc train + đối chứng Greedy vs CTC BeamLM).
"""

import argparse
import json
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

FLASH_V4_DIR = Path(__file__).resolve().parent.parent / "flash_v4"
FLASH_V42_DIR = Path(__file__).resolve().parent.parent / "flash_v4_2"
FLASH_V43_DIR = Path(__file__).resolve().parent
for p in (FLASH_V4_DIR, FLASH_V42_DIR, FLASH_V43_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ctc_beam_decoder import VietnameseDistilledLM, ctc_prefix_beam_search
from dataset import Vocab
from dataset_v43 import preprocess_v43_line_rgb
from model_v43 import FlashRepSVTRv43
from train import compute_metrics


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
    print(f"[EXPORT v4.3] FP32={out_fp32.stat().st_size/1048576:.2f}MB | INT8={out_int8.stat().st_size/1048576:.2f}MB", flush=True)


def eval_manifest_v43(sess, vocab: Vocab, manifest: Path, max_samples: int = 300, use_beam: bool = False, lm=None):
    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()][:max_samples]
    preds, refs = [], []
    in_name = sess.get_inputs()[0].name
    t0 = time.perf_counter()
    for r in rows:
        im = cv2.imread(r["image"], cv2.IMREAD_COLOR)
        if im is None:
            continue
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        chw = preprocess_v43_line_rgb(rgb, img_h=48, max_w=1024, pad_multiple=4)
        logits = sess.run(None, {in_name: chw[None, ...].astype(np.float32)})[0][:, 0, :]
        if use_beam and lm is not None:
            txt, _ = ctc_prefix_beam_search(logits, vocab.tokens, lm=lm, beam_width=6, top_k=5, lm_weight=0.35)
        else:
            txt = vocab.decode_ctc_greedy(logits.argmax(axis=-1).tolist())
        preds.append(txt)
        refs.append(r["text"])
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(preds))
    m = compute_metrics(preds, refs)
    m["ms"] = round(ms, 2)
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("/home/antigravity/flash_v4_train/runs/flash_v4_3/checkpoint_best.pt"))
    parser.add_argument("--vocab", type=Path, default=Path("05-models/flash_v4.2_vocab.txt"))
    parser.add_argument("--out-fp32", type=Path, default=Path("/home/antigravity/flash_v4_train/export/flash_v4.3_fp32.onnx"))
    parser.add_argument("--out-int8", type=Path, default=Path("05-models/flash_v4.3_int8.onnx"))
    parser.add_argument("--beam", action="store_true")
    args = parser.parse_args()

    export_models(args.ckpt, args.out_fp32, args.out_int8)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(args.out_int8), sess_options=opts, providers=["CPUExecutionProvider"])
    vocab = Vocab(args.vocab)
    lm = VietnameseDistilledLM() if args.beam else None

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
        res = eval_manifest_v43(sess, vocab, mp, max_samples=lim, use_beam=args.beam, lm=lm)
        report[name] = res
        print(f"  [{name:8s}] CER={res['cer']:5.2f}% | WER={res['wer']:6.2f}% | Dia={res['dia_err']:5.2f}% | Exact={res['exact']:5.2f}% | {res['ms']} ms/line", flush=True)

    out_json = Path("/home/antigravity/flash_v4_train/eval_v43_int8_summary.json")
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
