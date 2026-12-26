#!/usr/bin/env python3
"""
Xuất Flash v4.2 checkpoint -> flash_v4.2_fp32.onnx (đã bỏ SGM + reparameterize)
-> flash_v4.2_int8.onnx (Selective INT8 Per-Channel: giữ FP32 cho Depthwise Conv & lớp đầu/cuối).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from model_v42 import FlashRepSVTRv42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-fp32", type=Path, required=True)
    parser.add_argument("--out-int8", type=Path, required=True)
    parser.add_argument("--use-ema", action="store_true", default=True)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    args.out_fp32.parent.mkdir(parents=True, exist_ok=True)
    args.out_int8.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    num_classes = ckpt.get("num_classes", 270)
    sd = ckpt.get("ema_state_dict") if (args.use_ema and "ema_state_dict" in ckpt) else ckpt["model_state_dict"]
    has_sgm = any(k.startswith("sgm.") for k in sd.keys())

    model = FlashRepSVTRv42(num_classes=num_classes, use_sgm=has_sgm, drop_rate=0.0, attn_drop_rate=0.0)
    model.load_state_dict(sd, strict=True)
    model.eval()

    dummy = torch.randn(1, 3, 48, 320)
    with torch.no_grad():
        ref_before = model(dummy, return_sgm=False).numpy()

    model.strip_sgm_and_reparameterize()
    with torch.no_grad():
        ref_after = model(dummy).numpy()
    print(f"[Strip SGM + Reparam] max_abs_diff = {float(np.max(np.abs(ref_before - ref_after))):.3e}")

    torch.onnx.export(
        model,
        dummy,
        str(args.out_fp32),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={
            "image": {0: "batch", 3: "width"},
            "logits": {0: "time", 1: "batch"},
        },
        dynamo=False,
    )
    onnx.checker.check_model(str(args.out_fp32))

    prep = args.out_fp32.with_name(args.out_fp32.stem + "_prep.onnx")
    quant_pre_process(str(args.out_fp32), str(prep), skip_symbolic_shape=False)

    m = onnx.load(str(prep))
    exclude_nodes = []
    for node in m.graph.node:
        if node.op_type == "Conv":
            groups = 1
            for attr in node.attribute:
                if attr.name == "group":
                    groups = attr.i
            if groups > 1 or "features.0" in node.name:
                exclude_nodes.append(node.name)
        elif "fc" in node.name.lower() or node.name == m.graph.node[-1].name:
            exclude_nodes.append(node.name)

    quantize_dynamic(
        str(prep),
        str(args.out_int8),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        nodes_to_exclude=exclude_nodes,
    )
    prep.unlink(missing_ok=True)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    s_fp32 = ort.InferenceSession(str(args.out_fp32), sess_options=opts, providers=["CPUExecutionProvider"])
    s_int8 = ort.InferenceSession(str(args.out_int8), sess_options=opts, providers=["CPUExecutionProvider"])
    inp = dummy.numpy()
    o_fp32 = s_fp32.run(None, {"image": inp})[0]
    o_int8 = s_int8.run(None, {"image": inp})[0]

    for _ in range(3):
        s_int8.run(None, {"image": inp})
    t0 = time.perf_counter()
    for _ in range(15):
        s_int8.run(None, {"image": inp})
    ms = (time.perf_counter() - t0) * 1000.0 / 15.0

    print(f"[FP32] {args.out_fp32.name} | {args.out_fp32.stat().st_size/1048576:.2f} MB | diff_vs_pt={float(np.max(np.abs(ref_after-o_fp32))):.3e}")
    print(f"[INT8] {args.out_int8.name} | {args.out_int8.stat().st_size/1048576:.2f} MB | excluded={len(exclude_nodes)} | {ms:.1f} ms/line")


if __name__ == "__main__":
    main()
