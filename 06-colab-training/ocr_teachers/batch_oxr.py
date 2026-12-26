#!/usr/bin/env python3
"""Time-budgeted batch runner for OXR-1.0 via CrispEmbed native document route."""
import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

CRISPEMBED_BIN = os.path.expanduser("~/ocr_teachers/CrispEmbed/build/crispembed")
MODEL_DIR = os.path.expanduser("~/ocr_teachers/models/oxr-1.0")
REC_GGUF = os.path.join(MODEL_DIR, "oxr-1.0-f16.gguf")
LAYOUT_GGUF = os.path.join(MODEL_DIR, "oxr-1.0-dfine-layout-f32.gguf")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def load_done(out_jsonl: Path) -> set[str]:
    done = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("image") and not obj.get("error"):
                    done.add(obj["image"])
            except Exception:
                pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="/home/antigravity/ocr_teachers/input_toan11_20")
    ap.add_argument("--output", default="/home/antigravity/ocr_teachers/outputs/oxr_1.0.jsonl")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-seconds", type=int, default=220)
    ap.add_argument("--max-pages", type=int, default=5)
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    out_jsonl = Path(args.output)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    images = sorted(in_dir.glob("*.png"))
    done = load_done(out_jsonl)
    todo = [p for p in images if p.name not in done]
    print(f"[OXR-1.0] done={len(done)}/{len(images)}, todo={len(todo)}", flush=True)
    if not todo:
        return

    env = os.environ.copy()
    env["CRISPEMBED_OXR"] = "1"
    env["CRISPEMBED_OXR_NATIVE_DOC"] = "1"
    env["CRISPEMBED_ACCEPT_OXR_LICENSE"] = "1"

    batch_start = time.time()
    ran = 0
    with out_jsonl.open("a", encoding="utf-8") as fout:
        for img in todo:
            if ran > 0 and (time.time() - batch_start) >= args.max_seconds:
                break
            if ran >= args.max_pages:
                break
            cmd = [
                CRISPEMBED_BIN,
                "-t", str(args.threads),
                "-m", REC_GGUF,
                "--oxr-document", str(img),
                "--oxr-doc-format", "markdown",
                "--oxr-doc-options", '{"allow_truncated_content":true,"score_threshold":0.45,"max_new_tokens":512,"model_options":{"repetition_penalty":1.15}}',
                "--oxr-layout-model", LAYOUT_GGUF,
            ]
            t0 = time.time()
            err, text = None, ""
            try:
                res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=560)
                if res.returncode != 0:
                    err = (res.stderr or res.stdout or f"exit {res.returncode}")[-500:]
                text = res.stdout or ""
            except Exception as e:
                err = str(e)
            elapsed = round(time.time() - t0, 2)
            cjk = CJK_RE.findall(text) if text else []
            print(
                f"[OXR-1.0] {img.name} -> {elapsed}s | chars={len(text)} | cjk={len(cjk)} | err={err}",
                flush=True,
            )
            if err is None:
                rec = {
                    "model": "OXR-1.0-F16",
                    "image": img.name,
                    "elapsed_sec": elapsed,
                    "peak_rss_mb": 0.0,
                    "has_cjk": len(cjk) > 0,
                    "cjk_count": len(cjk),
                    "error": None,
                    "text": text,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
            ran += 1


if __name__ == "__main__":
    main()
