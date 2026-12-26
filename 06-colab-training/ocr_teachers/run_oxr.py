#!/usr/bin/env python3
"""Runner for OXR-1.0 (F16 + DFINE layout) via CrispEmbed CLI.
Sets CRISPEMBED_OXR=1 and CRISPEMBED_ACCEPT_OXR_LICENSE=1 automatically.
"""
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
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if obj.get("image"):
                        done.add(obj["image"])
                except Exception:
                    pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default=os.path.expanduser("~/ocr_teachers/input"))
    ap.add_argument("--output", default=os.path.expanduser("~/ocr_teachers/outputs/oxr_1.0.jsonl"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    out_jsonl = Path(args.output)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    images = sorted([p for p in in_dir.iterdir() if p.suffix.lower() in exts])
    if args.limit > 0:
        images = images[: args.limit]

    done = load_done(out_jsonl)
    todo = [p for p in images if p.name not in done]
    print(f"[OXR-1.0] Found {len(images)} images, {len(done)} done, {len(todo)} todo.", flush=True)
    if not todo:
        return

    env = os.environ.copy()
    env["CRISPEMBED_OXR"] = "1"
    env["CRISPEMBED_OXR_NATIVE_DOC"] = "1"
    env["CRISPEMBED_ACCEPT_OXR_LICENSE"] = "1"

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for img in todo:
            cmd = [
                CRISPEMBED_BIN,
                "-t", str(args.threads),
                "-m", REC_GGUF,
                "--oxr-document", str(img),
                "--oxr-doc-format", "markdown",
                "--oxr-doc-options", '{"allow_truncated_content":true}',
            ]
            if os.path.exists(LAYOUT_GGUF):
                cmd += ["--oxr-layout-model", LAYOUT_GGUF]
            t0 = time.time()
            err = None
            text = ""
            try:
                res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
                if res.returncode != 0:
                    err = (res.stderr or res.stdout or f"exit {res.returncode}")[-500:]
                text = res.stdout or ""
            except Exception as e:
                err = str(e)
            elapsed = round(time.time() - t0, 2)
            cjk_hits = CJK_RE.findall(text) if text else []
            rec = {
                "model": "OXR-1.0-F16",
                "image": img.name,
                "elapsed_sec": elapsed,
                "peak_rss_mb": 0.0,
                "has_cjk": len(cjk_hits) > 0,
                "cjk_count": len(cjk_hits),
                "error": err,
                "text": text,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            print(
                f"[OXR-1.0] {img.name} -> {elapsed}s | chars={len(text)} | cjk={len(cjk_hits)} | err={bool(err)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
