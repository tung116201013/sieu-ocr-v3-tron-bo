#!/usr/bin/env python3
"""Runner for LightOnOCR-3-4B (Q8_0 + BF16 mmproj) via llama.cpp llama-server.
IMPORTANT: Always passes chat_template_kwargs.enable_thinking = False to avoid empty output.
Default prompt is "grounding" for best table/chart extraction.
"""
import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
import requests

LLAMA_SERVER = os.path.expanduser("~/ocr_teachers/llama.cpp/build/bin/llama-server")
MODEL_DIR = os.path.expanduser("~/ocr_teachers/models/lightonocr-3-4b")
MODEL_GGUF = os.path.join(MODEL_DIR, "LightOnOCR-3-4B.Q8_0.gguf")
MMPROJ_GGUF = os.path.join(MODEL_DIR, "LightOnOCR-3-4B.mmproj-bf16.gguf")
DEFAULT_PORT = 8083

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def wait_for_server(port: int, timeout: int = 180) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def get_peak_rss_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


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


def encode_image(path: Path) -> str:
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    ext = path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext or 'png'}"
    return f"data:{mime};base64,{b64}"


def run_inference(port: int, img_path: Path, prompt: str, max_tokens: int) -> str:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": encode_image(img_path)}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = requests.post(url, json=payload, timeout=600)
    r.raise_for_status()
    data = r.json()
    content = data["choices"][0]["message"]["content"] or ""
    content = re.sub(r"^\s*<think>\s*</think>\s*", "", content)
    return content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default=os.path.expanduser("~/ocr_teachers/input"))
    ap.add_argument("--output", default=os.path.expanduser("~/ocr_teachers/outputs/lightonocr_3_4b.jsonl"))
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--image-max-tokens", type=int, default=1024)
    ap.add_argument("--prompt", default="")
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
    print(f"[LightOnOCR-3-4B] Found {len(images)} images, {len(done)} done, {len(todo)} todo.", flush=True)
    if not todo:
        return

    cmd = [
        LLAMA_SERVER,
        "-m", MODEL_GGUF,
        "--mmproj", MMPROJ_GGUF,
        "-c", str(args.ctx),
        "-t", str(args.threads),
        "--image-max-tokens", str(args.image_max_tokens),
        "--reasoning", "off",
        "--reasoning-budget", "0",
        "--reasoning-format", "none",
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    print(f"[LightOnOCR-3-4B] Starting llama-server: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        if not wait_for_server(args.port, timeout=240):
            print("[LightOnOCR-3-4B] ERROR: server failed to start!", flush=True)
            sys.exit(1)
        print(f"[LightOnOCR-3-4B] Server ready on port {args.port} (PID {proc.pid})", flush=True)

        with out_jsonl.open("a", encoding="utf-8") as fout:
            for img in todo:
                t0 = time.time()
                err = None
                text = ""
                try:
                    text = run_inference(args.port, img, args.prompt, args.max_tokens)
                except Exception as e:
                    err = str(e)
                elapsed = round(time.time() - t0, 2)
                cjk_hits = CJK_RE.findall(text) if text else []
                rec = {
                    "model": "LightOnOCR-3-4B-Q8_0",
                    "image": img.name,
                    "prompt": args.prompt,
                    "elapsed_sec": elapsed,
                    "peak_rss_mb": round(get_peak_rss_mb(proc.pid), 1),
                    "has_cjk": len(cjk_hits) > 0,
                    "cjk_count": len(cjk_hits),
                    "error": err,
                    "text": text,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                print(
                    f"[LightOnOCR-3-4B] {img.name} -> {elapsed}s | chars={len(text)} | cjk={len(cjk_hits)} | peak_rss={rec['peak_rss_mb']}MB | err={err}",
                    flush=True,
                )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        print("[LightOnOCR-3-4B] Server stopped.", flush=True)


if __name__ == "__main__":
    main()
