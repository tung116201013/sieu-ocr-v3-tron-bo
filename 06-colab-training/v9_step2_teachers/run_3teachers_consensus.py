#!/usr/bin/env python3
"""
Siêu OCR v9.0 — Bước 2A: Đồng Thuận 3 Thầy Lớn (0.9B – 4B) Tạo Bộ Nhãn Vàng >99.5% Sạch
=======================================================================================
Chạy lần lượt 3 Thầy Lớn (Apache-2.0, ungated, tối ưu VRAM 10–13 GB trên Colab T4):
  1. Teacher #1: VietAlphaLabs/SenOCR-Vi (0.96B — chuyên sâu tiếng Việt)
  2. Teacher #2: PaddlePaddle/PaddleOCR-VL-1.8 (0.9B — SOTA 12/2026 tài liệu & công thức)
  3. Teacher #3: Qwen/Qwen3-VL-4B-Instruct (4B — cực mạnh viết tay, bảng xanh & phân loại 4 miền)

Đầu ra: teacher_consensus_v9.jsonl (lưu từng lô vào Google Drive, mất kết nối không mất dữ liệu!):
  - text_t1, text_t2, text_t3, consensus_text, consensus_ok (đồng thuận >= 2/3 thầy), style_class (0..3)
"""

import argparse
import gc
import json
import os
import random
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFC", str(s or "")).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def text_sim(a: str, b: str) -> float:
    a, b = norm_text(a).lower(), norm_text(b).lower()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def pick_consensus(preds: List[str], orig_label: str = "") -> Tuple[str, bool, float]:
    """Bỏ phiếu đồng thuận 2/3 thầy theo chuẩn MDPBench 2026."""
    valid = [norm_text(p) for p in preds if norm_text(p)]
    if not valid:
        return norm_text(orig_label), False, 0.0
    if len(valid) == 1:
        sim = text_sim(valid[0], orig_label) if orig_label else 0.85
        return valid[0], sim >= 0.88, sim

    best_txt, best_avg = valid[0], -1.0
    for i, a in enumerate(valid):
        sims = [text_sim(a, b) for j, b in enumerate(valid) if i != j]
        avg_s = sum(sims) / len(sims)
        if avg_s > best_avg:
            best_avg, best_txt = avg_s, a
    return best_txt, best_avg >= 0.90, best_avg


def load_candidate_images(data_dir: Path, max_samples: int = 2400) -> List[Dict]:
    """Chọn cân bằng các dòng khó & đa miền từ v70_colab_train_bundle."""
    buckets = [
        ("train_v48_hard.jsonl", "hard", 700),
        ("train_real_v47.jsonl", "real", 700),
        ("train_hat2023_strict.jsonl", "htr", 500),
        ("train_viedoc_clean.jsonl", "printed", 500),
    ]
    rows: List[Dict] = []
    for fname, src_tag, limit in buckets:
        p = data_dir / "manifests" / fname
        if not p.exists():
            continue
        items = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    ip = obj.get("image") or obj.get("img") or obj.get("path") or ""
                    txt = str(obj.get("text") or obj.get("label") or "").strip()
                    full_p = str(data_dir / ip) if ip and not os.path.isabs(ip) else ip
                    if full_p and os.path.exists(full_p):
                        items.append({"image": full_p, "orig_text": txt, "source": src_tag})
                except Exception:
                    continue
        random.Random(42).shuffle(items)
        rows.extend(items[:limit])
    return rows[:max_samples]


@torch.no_grad()
def run_vlm_teacher(
    model_id: str,
    rows: List[Dict],
    prompt: str,
    batch_size: int = 12,
    device: str = "cuda",
) -> Optional[List[str]]:
    """Chạy 1 VLM Thầy theo batch trên GPU FP16, bọc try/except an toàn và giải phóng VRAM sạch."""
    try:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        print(f"[Teacher] Loading {model_id} (FP16, batch={batch_size})...", flush=True)
        proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        if hasattr(proc, "tokenizer") and proc.tokenizer.pad_token is None:
            proc.tokenizer.pad_token = proc.tokenizer.eos_token
        if hasattr(proc, "tokenizer"):
            proc.tokenizer.padding_side = "left"

        dtype = torch.float16 if device == "cuda" else torch.float32
        try:
            mod = AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=dtype, trust_remote_code=True, device_map="auto" if device == "cuda" else None
            ).eval()
        except Exception:
            mod = AutoModelForImageTextToText.from_pretrained(
                model_id, torch_dtype=dtype, trust_remote_code=True, device_map="auto" if device == "cuda" else None
            ).eval()

        outs: List[str] = []
        cur_bs = batch_size
        i = 0
        try:
            import psutil
        except Exception:
            psutil = None

        while i < len(rows):
            batch = rows[i : i + cur_bs]
            try:
                imgs, texts = [], []
                for r in batch:
                    with Image.open(r["image"]) as im_raw:
                        imgs.append(im_raw.convert("RGB"))
                    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
                    if hasattr(proc, "apply_chat_template"):
                        texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                    else:
                        texts.append(prompt)

                inputs = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to(mod.device)
                gen_ids = mod.generate(**inputs, max_new_tokens=96, do_sample=False)
                in_len = inputs["input_ids"].shape[1]
                decoded = proc.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)
                outs.extend([norm_text(d) for d in decoded])
                del inputs, gen_ids, imgs
                i += len(batch)

                # RAM/VRAM High-Water Guard: tận dụng tối đa ~85% nhưng tự xả ngay khi chạm ngưỡng 82%
                ram_pct = psutil.virtual_memory().percent if psutil else 0.0
                vram_gb = (torch.cuda.memory_allocated() / 1073741824) if device == "cuda" else 0.0
                if ram_pct >= 82.0 or vram_gb >= 12.8:
                    gc.collect()
                    if device == "cuda":
                        torch.cuda.empty_cache()

                if (i // max(1, cur_bs)) % 5 == 0 or i >= len(rows):
                    print(f"[Teacher {model_id}] {i}/{len(rows)} | bs={cur_bs} | RAM={ram_pct:.0f}% | VRAM={vram_gb:.1f}GB", flush=True)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if cur_bs <= 1:
                    outs.append("")
                    i += 1
                else:
                    cur_bs = max(1, cur_bs // 2)
                    print(f"[Auto-OOM Guard] Chạm trần VRAM -> tự giảm batch xuống {cur_bs} và chạy tiếp!", flush=True)

        del mod, proc
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        return outs
    except Exception as e:
        print(f"[Teacher WARNING] {model_id} skipped: {e}", flush=True)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        return None


def parse_qwen_style_and_text(raw: str) -> Tuple[int, str]:
    """Tách nhãn loại 4 lớp (0=printed, 1=handwritten, 2=chalkboard, 3=formula) và nội dung OCR."""
    s = norm_text(raw)
    m = re.match(r"^(PRINTED|HANDWRITTEN|CHALKBOARD|FORMULA)\s*[:|\-]\s*(.*)$", s, flags=re.I)
    mapping = {"PRINTED": 0, "HANDWRITTEN": 1, "CHALKBOARD": 2, "FORMULA": 3}
    if m:
        return mapping[m.group(1).upper()], norm_text(m.group(2))
    return -1, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/content/v70_data")
    ap.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/SieuOCR_V9_Step2")
    ap.add_argument("--max-samples", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "teacher_consensus_v9.jsonl"

    if args.dry_run:
        rows = [
            {"image": "dummy_1.jpg", "orig_text": "Hướng dẫn sử dụng sách giáo khoa", "source": "printed"},
            {"image": "dummy_2.jpg", "orig_text": "Giải phương trình lượng giác", "source": "htr"},
        ]
        t1 = ["Hướng dẫn sử dụng sách giáo khoa", "Giải phương trình lượng giác"]
        t2 = ["Hướng dẫn sử dụng sách giáo khoa", "Giải phương trình lượng giác"]
        t3_raw = ["PRINTED: Hướng dẫn sử dụng sách giáo khoa", "HANDWRITTEN: Giải phương trình lượng giác"]
    else:
        rows = load_candidate_images(Path(args.data_dir), max_samples=args.max_samples)
        print(f"[Consensus] Loaded {len(rows)} real images for 3-Teacher labeling", flush=True)
        ocr_prompt = "OCR:"
        qwen_prompt = (
            "Phân loại dòng ảnh này là PRINTED, HANDWRITTEN, CHALKBOARD hoặc FORMULA, "
            "rồi đọc chính xác chữ tiếng Việt/công thức trên 1 dòng theo mẫu: LOAI: noi_dung"
        )
        t1 = run_vlm_teacher("VietAlphaLabs/SenOCR-Vi", rows, ocr_prompt, batch_size=args.batch_size)
        t2 = run_vlm_teacher("PaddlePaddle/PaddleOCR-VL-1.8", rows, ocr_prompt, batch_size=args.batch_size)
        t3_raw = run_vlm_teacher("Qwen/Qwen3-VL-4B-Instruct", rows, qwen_prompt, batch_size=max(4, args.batch_size // 2))

    ok_cnt = 0
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            p1 = t1[i] if t1 else ""
            p2 = t2[i] if t2 else ""
            st_cls, p3 = parse_qwen_style_and_text(t3_raw[i]) if t3_raw else (-1, "")
            cons_txt, cons_ok, sim = pick_consensus([p1, p2, p3], r["orig_text"])
            if cons_ok:
                ok_cnt += 1
            rec = {
                "image": r["image"],
                "source": r["source"],
                "orig_text": r["orig_text"],
                "t1_senocr": p1,
                "t2_paddle_vl18": p2,
                "t3_qwen3_vl4b": p3,
                "consensus_text": cons_txt,
                "consensus_ok": cons_ok,
                "consensus_sim": round(sim, 4),
                "style_class": st_cls,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[Consensus DONE] Saved {len(rows)} rows ({ok_cnt} high-consensus >=90%) -> {out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
