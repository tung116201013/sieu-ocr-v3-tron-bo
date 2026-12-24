#!/usr/bin/env python3
"""Sequential runner for all 4 OCR teacher models (prevents OOM by running one server at a time).
Generates outputs/summary_report.md after running.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

BASE = Path(os.path.expanduser("~/ocr_teachers"))
OUT_DIR = BASE / "outputs"

RUNNERS = [
    ("PaddleOCR-VL-1.8-BF16", BASE / "run_paddle.py", OUT_DIR / "paddleocr_vl_1.8.jsonl"),
    ("Xiaomi-OCR-0-BF16", BASE / "run_xiaomi.py", OUT_DIR / "xiaomi_ocr_0.jsonl"),
    ("LightOnOCR-3-4B-Q8_0", BASE / "run_lighton.py", OUT_DIR / "lightonocr_3_4b.jsonl"),
    ("OXR-1.0-F16", BASE / "run_oxr.py", OUT_DIR / "oxr_1.0.jsonl"),
]


def write_summary():
    report = ["# OCR Teachers Summary Report\n"]
    for name, _, jsonl_path in RUNNERS:
        report.append(f"## {name}\n")
        if not jsonl_path.exists():
            report.append("- Chưa có kết quả.\n")
            continue
        rows = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if not rows:
            report.append("- File JSONL rỗng.\n")
            continue
        ok = [r for r in rows if not r.get("error") and r.get("text", "").strip()]
        empty = [r for r in rows if not r.get("error") and not r.get("text", "").strip()]
        errs = [r for r in rows if r.get("error")]
        cjk = [r for r in rows if r.get("has_cjk")]
        avg_t = sum(r.get("elapsed_sec", 0) for r in rows) / len(rows)
        peak = max((r.get("peak_rss_mb", 0) for r in rows), default=0)
        report.append(f"- Tổng số ảnh: **{len(rows)}** (OK: {len(ok)}, Rỗng: {len(empty)}, Lỗi: {len(errs)})")
        report.append(f"- Thời gian trung bình/trang: **{avg_t:.2f}s**")
        report.append(f"- Peak RSS: **{peak:.1f} MB**")
        report.append(f"- Số trang lẫn ký tự CJK: **{len(cjk)}**\n")

    summary_path = OUT_DIR / "summary_report.md"
    summary_path.write_text("\n".join(report), encoding="utf-8")
    print(f"[run_all] Wrote {summary_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default=str(BASE / "input"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, script, out_jsonl in RUNNERS:
        print(f"\n=== Running {name} ===", flush=True)
        cmd = [sys.executable, str(script), "--input-dir", args.input_dir, "--output", str(out_jsonl)]
        if args.limit > 0:
            cmd += ["--limit", str(args.limit)]
        subprocess.run(cmd, check=False)

    write_summary()


if __name__ == "__main__":
    main()
