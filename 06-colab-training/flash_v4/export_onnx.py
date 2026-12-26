#!/usr/bin/env python3
"""
Xuất Flash v4.1 từ PyTorch checkpoint -> FP32 ONNX (đã reparameterize) -> INT8 ONNX.
Hỗ trợ 3 chiến lược INT8 (Static QDQ calibrated trên ảnh thật, Dynamic per-channel, Dynamic MatMul/Gemm)
và kiểm chứng sai số logits + argmax agreement + tốc độ trên onnxruntime.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from dataset import resize_and_normalize_rgb
from model import FlashRepSVTR


class LineCalibrationReader(CalibrationDataReader):
    def __init__(self, manifest_path: Path, max_samples: int = 64):
        self.samples = []
        if manifest_path and manifest_path.exists():
            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                img = cv2.imread(rec["image"], cv2.IMREAD_COLOR)
                if img is None:
                    continue
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                chw = resize_and_normalize_rgb(rgb, img_h=48, max_w=384, pad_multiple=8)
                self.samples.append({"image": chw[None, ...].astype(np.float32)})
                if len(self.samples) >= max_samples:
                    break
        self._iter = iter(self.samples)

    def get_next(self):
        return next(self._iter, None)

    def rewind(self):
        self._iter = iter(self.samples)


def bench_session(onnx_path: Path, ref_out: np.ndarray, test_inp: np.ndarray, label: str):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": test_inp})[0]
    diff = float(np.max(np.abs(ref_out - out)))
    agree = float(np.mean(ref_out.argmax(axis=-1) == out.argmax(axis=-1)) * 100.0)
    for _ in range(3):
        sess.run(None, {"image": test_inp})
    t0 = time.perf_counter()
    for _ in range(15):
        sess.run(None, {"image": test_inp})
    ms = (time.perf_counter() - t0) * 1000.0 / 15.0
    sz = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[{label}] {onnx_path.name} | {sz:.2f} MB | max_diff={diff:.3e} | argmax_agree={agree:.2f}% | {ms:.1f} ms/line")
    return {"path": str(onnx_path), "size_mb": round(sz, 2), "max_diff": diff, "agree_pct": round(agree, 2), "ms": round(ms, 2)}


def main():
    parser = argparse.ArgumentParser(description="Export Flash v4.1 checkpoint to FP32 & INT8 ONNX")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-fp32", type=Path, required=True)
    parser.add_argument("--out-int8", type=Path, required=True)
    parser.add_argument("--calib-manifest", type=Path, default=Path("/home/antigravity/flash_v4_train/dataset/toan11/val_toan11.jsonl"))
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

    # Use a real image for accuracy verification if available
    reader = LineCalibrationReader(args.calib_manifest, max_samples=48)
    test_inp = reader.samples[0]["image"] if reader.samples else np.random.randn(1, 3, 48, 320).astype(np.float32)
    dummy = torch.from_numpy(test_inp)

    with torch.no_grad():
        ref_before = model(dummy).numpy()
    model.reparameterize()
    with torch.no_grad():
        ref_after = model(dummy).numpy()
    print(f"[Reparam] max_abs_diff = {float(np.max(np.abs(ref_before - ref_after))):.3e}")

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

    # Run ORT quantization pre-process
    prep_path = args.out_fp32.with_name(args.out_fp32.stem + "_prep.onnx")
    quant_pre_process(str(args.out_fp32), str(prep_path), skip_symbolic_shape=False)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess_fp32 = ort.InferenceSession(str(args.out_fp32), sess_options=opts, providers=["CPUExecutionProvider"])
    out_fp32 = sess_fp32.run(None, {"image": test_inp})[0]
    bench_session(args.out_fp32, ref_after, test_inp, "FP32")

    # Candidate 1: Static QDQ INT8 calibrated on real Toán 11 lines (best accuracy + ~4.7 MB)
    cand_static = args.out_int8.with_name(args.out_int8.stem + "_static_qdq.onnx")
    candidates = []
    if reader.samples:
        try:
            reader.rewind()
            quantize_static(
                model_input=str(prep_path),
                model_output=str(cand_static),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                calibrate_method=CalibrationMethod.MinMax,
            )
            candidates.append(bench_session(cand_static, out_fp32, test_inp, "INT8_STATIC_QDQ"))
        except Exception as e:
            print(f"[Warn] Static QDQ failed: {e}")

    # Candidate 2: Dynamic INT8 per-channel (Conv + MatMul + Gemm)
    cand_dyn_pc = args.out_int8.with_name(args.out_int8.stem + "_dyn_pc.onnx")
    try:
        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(cand_dyn_pc),
            weight_type=QuantType.QUInt8,
            per_channel=True,
        )
        candidates.append(bench_session(cand_dyn_pc, out_fp32, test_inp, "INT8_DYN_PC"))
    except Exception as e:
        print(f"[Warn] Dynamic per-channel failed: {e}")

    # Candidate 3: Dynamic INT8 only MatMul/Gemm (near-lossless, ~11 MB)
    cand_dyn_mm = args.out_int8.with_name(args.out_int8.stem + "_dyn_mm.onnx")
    try:
        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(cand_dyn_mm),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        candidates.append(bench_session(cand_dyn_mm, out_fp32, test_inp, "INT8_DYN_MM"))
    except Exception as e:
        print(f"[Warn] Dynamic MatMul failed: {e}")

    # Pick best compact (<= 6 MB) candidate with highest argmax_agree >= 90%, else highest argmax_agree overall
    compact_good = [c for c in candidates if c["size_mb"] <= 6.5 and c["agree_pct"] >= 90.0]
    best = max(compact_good, key=lambda c: c["agree_pct"]) if compact_good else max(candidates, key=lambda c: c["agree_pct"])
    Path(best["path"]).replace(args.out_int8)
    print(f"[SELECTED INT8] -> {args.out_int8} ({best})")

    # Cleanup temp files
    for p in [prep_path, cand_static, cand_dyn_pc, cand_dyn_mm]:
        if p.exists() and p != args.out_int8:
            p.unlink()


if __name__ == "__main__":
    main()
