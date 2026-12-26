#!/usr/bin/env python3
"""
Xuất Flash v4.1 từ PyTorch checkpoint -> FP32 ONNX (đã reparameterize) -> INT8 ONNX.
Kiểm chứng sai số logits & tốc độ inference bằng onnxruntime.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from model import FlashRepSVTR


def main():
    parser = argparse.ArgumentParser(description="Export Flash v4.1 checkpoint to FP32 & INT8 ONNX")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-fp32", type=Path, required=True)
    parser.add_argument("--out-int8", type=Path, required=True)
    parser.add_argument("--use-ema", action="store_true", default=True)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    args.out_fp32.parent.mkdir(parents=True, exist_ok=True)
    args.out_int8.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    num_classes = ckpt.get("num_classes", 230)
    model = FlashRepSVTR(num_classes=num_classes, drop_rate=0.0, attn_drop_rate=0.0)

    sd = ckpt.get("ema_state_dict") if (args.use_ema and "ema_state_dict" in ckpt) else ckpt["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    model.eval()

    dummy = torch.randn(1, 3, 48, 320)
    with torch.no_grad():
        ref_before = model(dummy).numpy()

    model.reparameterize()
    with torch.no_grad():
        ref_after = model(dummy).numpy()

    reparam_diff = float(np.max(np.abs(ref_before - ref_after)))
    print(f"[Reparam] max_abs_diff = {reparam_diff:.3e}")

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

    # Dynamic INT8 quantization (MatMul/Gemm/Conv where supported)
    quantize_dynamic(
        model_input=str(args.out_fp32),
        model_output=str(args.out_int8),
        weight_type=QuantType.QUInt8,
        per_channel=False,
        reduce_range=False,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess_fp32 = ort.InferenceSession(str(args.out_fp32), sess_options=opts, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(args.out_int8), sess_options=opts, providers=["CPUExecutionProvider"])

    np_inp = dummy.numpy()
    out_fp32 = sess_fp32.run(None, {"image": np_inp})[0]
    out_int8 = sess_int8.run(None, {"image": np_inp})[0]

    diff_fp32 = float(np.max(np.abs(ref_after - out_fp32)))
    diff_int8 = float(np.max(np.abs(out_fp32 - out_int8)))
    agree_pct = float(np.mean(out_fp32.argmax(axis=-1) == out_int8.argmax(axis=-1)) * 100.0)

    # Benchmark latency on 20 runs
    for _ in range(3):
        sess_int8.run(None, {"image": np_inp})
    t0 = time.perf_counter()
    for _ in range(20):
        sess_int8.run(None, {"image": np_inp})
    ms_int8 = (time.perf_counter() - t0) * 1000.0 / 20.0

    sz_fp32 = args.out_fp32.stat().st_size / (1024 * 1024)
    sz_int8 = args.out_int8.stat().st_size / (1024 * 1024)
    print(f"[FP32 ONNX] {args.out_fp32} | {sz_fp32:.2f} MB | max_diff_vs_pt={diff_fp32:.3e}")
    print(f"[INT8 ONNX] {args.out_int8} | {sz_int8:.2f} MB | max_diff_vs_fp32={diff_int8:.3e} | argmax_agree={agree_pct:.2f}% | {ms_int8:.1f} ms/line")


if __name__ == "__main__":
    main()
