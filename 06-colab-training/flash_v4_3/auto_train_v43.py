#!/usr/bin/env python3
"""
Chạy liên tục Flash v4.3 trên máy ảo CPU (không cần agent đánh thức mỗi 8 phút -> tiết kiệm tối đa token).
Tự động:
  1. Train liên tục từ checkpoint_last.pt -> 900 steps (chia 2 pha LR: Main 5e-4 -> Fine-tune 1.2e-4)
  2. Export flash_v4.3_fp32.onnx & flash_v4.3_int8.onnx (Selective INT8)
  3. Benchmark đầy đủ Greedy + CTC BeamLM trên 6 tập + samples/
  4. Đồng bộ checkpoint & ONNX lên Drive 5 TB + GitHub qua sync_all.py
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
RUN_DIR = Path("/home/antigravity/flash_v4_train/runs/flash_v4_3")
LOG_FILE = RUN_DIR / "auto_pipeline.log"

MANIFESTS = [
    "/home/antigravity/flash_v4_train/dataset/toan11/train_toan11.jsonl:3.5",
    "/home/antigravity/flash_v4_train/dataset_v42/vnondb/train_vnondb.jsonl:3.0",
    "/home/antigravity/flash_v4_train/dataset_v42/uit_hwdb/train_uit.jsonl:2.5",
    "/home/antigravity/flash_v4_train/dataset/viethtr/train_viethtr.jsonl:2.0",
    "/home/antigravity/flash_v4_train/dataset_v42/viethtr_s2/train_viethtr_s2.jsonl:2.0",
    "/home/antigravity/flash_v4_train/dataset_v42/real_printed/train_real_printed.jsonl:1.0",
    "/home/antigravity/flash_v4_train/dataset_v42/synth_v2/train_synth_v2.jsonl:1.2",
]


def run_cmd(cmd, log_f):
    log_f.write(f"\n>>> CMD: {' '.join(cmd)}\n")
    log_f.flush()
    p = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=log_f, stderr=subprocess.STDOUT)
    rc = p.wait()
    log_f.write(f"<<< RC={rc}\n")
    log_f.flush()
    return rc


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as log_f:
        log_f.write(f"\n=== AUTO FLASH v4.3 START {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        log_f.flush()

        # Phase 1: Main continuous training (step 92 -> 650, ~45 min CPU)
        cmd1 = [
            sys.executable,
            "06-colab-training/flash_v4_3/train_v43.py",
            "--resume", str(RUN_DIR / "checkpoint_last.pt"),
            "--train-manifests", *MANIFESTS,
            "--batch-size", "16",
            "--grad-accum", "2",
            "--max-steps", "650",
            "--max-minutes", "55",
            "--lr", "5e-4",
            "--backbone-lr-mult", "0.45",
            "--neck-lr-mult", "0.75",
            "--sgm-weight", "0.10",
            "--aug-strength", "0.45",
            "--warmup-steps", "40",
            "--total-steps", "950",
            "--val-every", "120",
            "--log-every", "25",
            "--threads", "4",
            "--seed", "103",
        ]
        run_cmd(cmd1, log_f)

        # Phase 2: Fine-tune low LR (step 650 -> 900, ~20 min CPU)
        cmd2 = [
            sys.executable,
            "06-colab-training/flash_v4_3/train_v43.py",
            "--resume", str(RUN_DIR / "checkpoint_best.pt"),
            "--train-manifests", *MANIFESTS,
            "--batch-size", "16",
            "--grad-accum", "2",
            "--max-steps", "900",
            "--max-minutes", "30",
            "--lr", "1.2e-4",
            "--backbone-lr-mult", "0.5",
            "--neck-lr-mult", "0.75",
            "--sgm-weight", "0.06",
            "--aug-strength", "0.25",
            "--warmup-steps", "20",
            "--total-steps", "950",
            "--val-every", "100",
            "--log-every", "25",
            "--threads", "4",
            "--seed", "204",
        ]
        run_cmd(cmd2, log_f)

        # Phase 3: Export ONNX & Full Benchmark (Greedy + BeamLM)
        run_cmd([sys.executable, "06-colab-training/flash_v4_3/export_and_eval_v43.py"], log_f)
        run_cmd([sys.executable, "06-colab-training/flash_v4_3/export_and_eval_v43.py", "--beam"], log_f)

        # Copy best checkpoint to export dir & upload heavy files to Drive 5 TB
        best_pt = RUN_DIR / "checkpoint_best.pt"
        exp_best = Path("/home/antigravity/flash_v4_train/export/flash_v4.3_best.pt")
        if best_pt.exists():
            shutil.copy2(best_pt, exp_best)
            run_cmd([sys.executable, "00-quan-ly-du-an/sync_all.py", "--heavy", str(exp_best), "--drive-folder", "03-flash-models", "--no-git"], log_f)

        fp32_p = Path("/home/antigravity/flash_v4_train/export/flash_v4.3_fp32.onnx")
        if fp32_p.exists():
            run_cmd([sys.executable, "00-quan-ly-du-an/sync_all.py", "--heavy", str(fp32_p), "--drive-folder", "03-flash-models", "--no-git"], log_f)

        int8_p = REPO_ROOT / "05-models/flash_v4.3_int8.onnx"
        if int8_p.exists():
            run_cmd([sys.executable, "00-quan-ly-du-an/sync_all.py", "--heavy", str(int8_p), "--drive-folder", "03-flash-models", "--no-git"], log_f)

        # Write done marker
        (RUN_DIR / "AUTO_DONE.flag").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")
        log_f.write(f"=== AUTO FLASH v4.3 DONE {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        log_f.flush()


if __name__ == "__main__":
    main()
