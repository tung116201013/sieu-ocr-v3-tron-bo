#!/usr/bin/env python3
"""Run N todo pages against an already-running llama-server using existing runner modules."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/antigravity/ocr_teachers")

CONFIGS = {
    "paddle": ("run_paddle", "PaddleOCR-VL-1.8-BF16", 8081, "paddleocr_vl_1.8.jsonl", "OCR:", 2048),
    "xiaomi": (
        "run_xiaomi",
        "Xiaomi-OCR-0-BF16",
        8082,
        "xiaomi_ocr_0.jsonl",
        "Extract all text, tables (HTML/Markdown), and mathematical formulas (LaTeX) from this image accurately.",
        2048,
    ),
    "lighton": ("run_lighton", "LightOnOCR-3-4B-Q8_0", 8083, "lightonocr_3_4b.jsonl", "", 2048),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(CONFIGS.keys()))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-seconds", type=int, default=290)
    ap.add_argument("--input-dir", default="/home/antigravity/ocr_teachers/input_toan11_20")
    args = ap.parse_args()

    mod_name, model_label, port, out_fn, prompt, max_tokens = CONFIGS[args.model]
    m = __import__(mod_name)
    in_dir = Path(args.input_dir)
    out_jsonl = Path("/home/antigravity/ocr_teachers/outputs") / out_fn
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    assert m.wait_for_server(port, timeout=180), f"Server on port {port} not ready"
    done = m.load_done(out_jsonl)
    todo = [p for p in sorted(in_dir.glob("*.png")) if p.name not in done][: args.batch_size]
    print(f"[{model_label}] done={len(done)}, running up to {len(todo)}: {[p.name for p in todo]}", flush=True)
    if not todo:
        return

    batch_start = time.time()
    ran = 0
    with out_jsonl.open("a", encoding="utf-8") as fout:
        for img in todo:
            if ran > 0 and (time.time() - batch_start) >= args.max_seconds:
                break
            ran += 1
            t0 = time.time()
            err, text = None, ""
            try:
                text = m.run_inference(port, img, prompt, max_tokens)
            except Exception as e:
                err = str(e)
            elapsed = round(time.time() - t0, 2)
            cjk = m.CJK_RE.findall(text) if text else []
            print(
                f"[{model_label}] {img.name} -> {elapsed}s | chars={len(text)} | cjk={len(cjk)} | err={err}",
                flush=True,
            )
            if err is None and text.strip():
                rec = {
                    "model": model_label,
                    "image": img.name,
                    "prompt": prompt,
                    "elapsed_sec": elapsed,
                    "peak_rss_mb": 0.0,
                    "has_cjk": len(cjk) > 0,
                    "cjk_count": len(cjk),
                    "error": None,
                    "text": text,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()


if __name__ == "__main__":
    main()
