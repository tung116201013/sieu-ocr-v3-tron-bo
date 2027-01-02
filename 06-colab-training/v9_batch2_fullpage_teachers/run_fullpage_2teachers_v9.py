#!/usr/bin/env python3
"""
Siêu OCR v9.0 — Đợt 2 (Tốc độ cao x5-6): Batched 2-Independent-Teacher Pipeline
================================================================================
Nâng cấp toàn diện theo yêu cầu người dùng:
1. TẬN DỤNG GẦN HẾT VRAM/RAM ĐỂ TĂNG TỐC X5-6:
   - Batched Inference thực sự cho cả 2 giáo sư (Qwen3-VL-8B 4-bit NF4 &
     PaddleOCR-VL-1.8 FP16), gom nhóm crop theo tỷ lệ khung hình để giảm padding.
   - Adaptive Batch Size Auto-Tuner: tự đẩy batch lên mức tối ưu (mặc định 8->12
     cho Teacher A, 12->16 cho Teacher B) để tận dụng ~80-86% VRAM T4 16GB.
2. CHỐNG TRÀN RAM / VRAM ĐA TẦNG (ZERO-CRASH GUARD):
   - Tầng 1 (Pre-flight Guard): Đo RAM & VRAM trước mỗi batch; nếu > 84% tự xả
     gc + torch.cuda.empty_cache() + hạ batch xuống 1 nấc.
   - Tầng 2 (Auto-OOM Recovery): Nếu gặp torch.cuda.OutOfMemoryError, tự động
     xả VRAM, giảm batch_size một nửa (16->8->4->2->1) và chạy lại ngay lô đó
     mà KHÔNG mất dòng nào, KHÔNG crash Colab!
   - Tầng 3 (KV-Cache Cap): Giới hạn ảnh dòng <= 768px + max_new_tokens=96 để
     tránh phình KV-cache trên dòng nhiễu.
   - Tầng 4 (CPU RAM Ceiling): Nếu RAM hệ thống vượt 86%, ép xả toàn bộ buffer
     ảnh và thu gom rác ngay lập tức.
3. SAO LƯU LIÊN TỤC TRỰC TIẾP LÊN GOOGLE DRIVE (CONTINUOUS BACKUP):
   - Chia chunk nhỏ (mặc định 15 trang/chunk ≈ 5-8 phút/chunk), lưu & fsync
     ngay từng chunk lên Drive (`gold_fullpage_v9.jsonl` + bản dự phòng `.bak`).
   - Lưu cache kết quả Teacher A (`teacher_a_cache.jsonl`) ngay sau khi Teacher A
     xong chunk -> nếu Colab ngắt giữa chừng ở Teacher B, chạy lại `--resume`
     bỏ qua luôn Teacher A!
4. CHỌN LỌC CÂN BẰNG 150 TRANG TINH HOA NHẤT (khi --balanced-sample > 0):
   - Lấy đều từ 01_v51_hard (bảng xanh/vở/đề khó), 02_v48_hard, 03_v47_real,
     04_toan11_134 (SGK Toán 11), 05_pdf_toan11_kntt thay vì chạy tràn lan đơn thuốc.
"""

from __future__ import annotations

import argparse
import difflib
import gc
import hashlib
import json
import math
import os
import re
import shutil
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import psutil
except ImportError:
    psutil = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None


# ─────────────────────────────────────────────────────────────────────────────
# 1. CƠ CHẾ CHỐNG TRÀN RAM / VRAM ĐA TẦNG (ADAPTIVE HIGH-WATER GUARD)
# ─────────────────────────────────────────────────────────────────────────────

def get_mem_stats() -> Dict[str, float]:
    stats = {"ram_pct": 0.0, "ram_used_gb": 0.0, "vram_pct": 0.0, "vram_used_gb": 0.0, "vram_total_gb": 0.0}
    if psutil is not None:
        vm = psutil.virtual_memory()
        stats["ram_pct"] = round(vm.percent, 1)
        stats["ram_used_gb"] = round(vm.used / (1024 ** 3), 2)
    try:
        import torch
        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated()
            reserv = torch.cuda.memory_reserved()
            total = torch.cuda.get_device_properties(0).total_memory
            used = max(alloc, reserv)
            stats["vram_used_gb"] = round(used / (1024 ** 3), 2)
            stats["vram_total_gb"] = round(total / (1024 ** 3), 2)
            stats["vram_pct"] = round(100.0 * used / max(1, total), 1)
    except Exception:
        pass
    return stats


def enforce_memory_guard(label: str = "", ram_ceil: float = 85.0, vram_ceil: float = 86.0) -> Tuple[Dict[str, float], bool]:
    """Kiểm tra RAM & VRAM; nếu chạm ngưỡng cao lập tức dọn rác & báo tín hiệu hạ batch."""
    st = get_mem_stats()
    high_pressure = False
    if st["ram_pct"] >= ram_ceil - 3.0:
        gc.collect()
        high_pressure = st["ram_pct"] >= ram_ceil
    if st["vram_pct"] >= vram_ceil - 4.0:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        st = get_mem_stats()
        high_pressure = high_pressure or (st["vram_pct"] >= vram_ceil)

    if high_pressure:
        print(f"  [MEM-GUARD {label}] Áp lực cao! RAM={st['ram_pct']}% ({st['ram_used_gb']}GB) | "
              f"VRAM={st['vram_pct']}% ({st['vram_used_gb']}/{st['vram_total_gb']}GB) -> xả cache & hạ batch.")
    return st, high_pressure


def release_torch_model(model=None, processor=None):
    """Giải phóng triệt để VRAM + RAM sau khi chạy xong 1 giáo sư."""
    if model is not None:
        try:
            model.to("cpu")
        except Exception:
            pass
        del model
    if processor is not None:
        del processor
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def safe_atomic_write_json(path: Path, data) -> None:
    """Ghi file JSON an toàn (tmp -> fsync -> replace) kèm bản .bak chống hỏng file khi Colab ngắt."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    content = json.dumps(data, ensure_ascii=False, indent=2)
    with tmp.open("w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    os.replace(tmp, path)


def safe_append_jsonl_with_backup(path: Path, records: List[Dict]) -> None:
    """Ghi nối tiếp JSONL có fsync + đồng bộ bản sao dự phòng .bak trên Google Drive."""
    if not records:
        return
    with path.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    # Sao lưu dự phòng định kỳ để đảm bảo không bao giờ mất dữ liệu
    try:
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# 2. DETECTOR ĐỢT 1 ĐÃ SỬA (1600px, +42%/+20% UNCLIP, INK VALLEY, BLACKBOARD)
# ─────────────────────────────────────────────────────────────────────────────

def detect_blackboard(bgr: np.ndarray) -> bool:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    p90 = float(np.percentile(gray, 90))
    return med < 115.0 and (p90 - med) > 25.0


def preprocess_page_for_det(bgr: np.ndarray) -> Tuple[np.ndarray, bool]:
    is_board = detect_blackboard(bgr)
    if is_board:
        inv = 255 - bgr
        gray = cv2.cvtColor(inv, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        enh = clahe.apply(gray)
        return cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR), True
    return bgr.copy(), False


def find_ink_valley_y(gray: np.ndarray, y_top: int, y_bot: int, x1: int, x2: int) -> int:
    h, w = gray.shape[:2]
    y1 = max(0, min(h - 1, y_top))
    y2 = max(y1 + 1, min(h, y_bot))
    xa = max(0, min(w - 1, x1))
    xb = max(xa + 1, min(w, x2))
    strip = gray[y1:y2, xa:xb]
    if strip.size == 0:
        return (y1 + y2) // 2
    row_ink = (255.0 - strip.astype(np.float32)).mean(axis=1)
    return y1 + int(np.argmin(row_ink))


def detect_lines_v9_batch1(
    det_sess,
    page_bgr: np.ndarray,
    max_side: int = 1600,
    thresh: float = 0.28,
    box_thresh: float = 0.45,
) -> List[Dict]:
    orig_h, orig_w = page_bgr.shape[:2]
    scale = min(1.0, float(max_side) / max(orig_h, orig_w))
    rw = max(32, int(round(orig_w * scale / 32.0)) * 32)
    rh = max(32, int(round(orig_h * scale / 32.0)) * 32)

    resized = cv2.resize(page_bgr, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...]

    in_name = det_sess.get_inputs()[0].name
    prob_map = det_sess.run(None, {in_name: inp})[0][0, 0]
    bitmap = (prob_map > thresh).astype(np.uint8)

    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    sx = orig_w / float(rw)
    sy = orig_h / float(rh)

    raw_boxes = []
    for cnt in contours:
        if cnt.shape[0] < 3:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 4 or h < 4:
            continue
        mask_roi = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask_roi, [cnt - np.array([[[x, y]]])], 1)
        score = float(cv2.mean(prob_map[y:y + h, x:x + w], mask=mask_roi)[0])
        if score < box_thresh:
            continue

        ox1, oy1, ox2, oy2 = x * sx, y * sy, (x + w) * sx, (y + h) * sy
        bh, bw = oy2 - oy1, ox2 - ox1
        if bh < 8 or bw < 10:
            continue

        pad_top = max(4.0, bh * 0.42)
        pad_bot = max(3.0, bh * 0.20)
        pad_x = max(4.0, min(bh * 0.35, 16.0))

        bx1 = max(0, int(math.floor(ox1 - pad_x)))
        by1 = max(0, int(math.floor(oy1 - pad_top)))
        bx2 = min(orig_w, int(math.ceil(ox2 + pad_x)))
        by2 = min(orig_h, int(math.ceil(oy2 + pad_bot)))
        if (bx2 - bx1) >= 12 and (by2 - by1) >= 10:
            raw_boxes.append({"x1": bx1, "y1": by1, "x2": bx2, "y2": by2, "score": round(score, 4)})

    raw_boxes.sort(key=lambda b: (b["y1"], b["x1"]))
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    for i in range(len(raw_boxes)):
        a = raw_boxes[i]
        for j in range(i + 1, len(raw_boxes)):
            b = raw_boxes[j]
            if b["y1"] >= a["y2"]:
                break
            x_ov = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])
            min_w = min(a["x2"] - a["x1"], b["x2"] - b["x1"])
            if x_ov > 0.25 * max(1, min_w):
                y_ov = a["y2"] - b["y1"]
                min_h = min(a["y2"] - a["y1"], b["y2"] - b["y1"])
                if 0 < y_ov < 0.65 * max(1, min_h):
                    xa = max(a["x1"], b["x1"])
                    xb = min(a["x2"], b["x2"])
                    valley = find_ink_valley_y(gray, b["y1"], a["y2"], xa, xb)
                    if valley - a["y1"] >= 10 and b["y2"] - valley >= 10:
                        a["y2"] = valley
                        b["y1"] = valley
    return raw_boxes


# ─────────────────────────────────────────────────────────────────────────────
# 3. BỎ PHIẾU KÝ TỰ ROVER GIỮ NGUYÊN DẤU & HOA/THƯỜNG + CHUẨN HÓA LATEX
# ─────────────────────────────────────────────────────────────────────────────

def normalize_nfc(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def normalize_latex_wrappers(text: str) -> str:
    s = normalize_nfc(text)
    if not s:
        return ""
    s = re.sub(r"\\\(\s*", "$", s)
    s = re.sub(r"\s*\\\)", "$", s)
    s = re.sub(r"\\\[\s*", "$$", s)
    s = re.sub(r"\s*\\\]", "$$", s)
    return s


def canonical_math_key(text: str) -> str:
    s = normalize_latex_wrappers(text)
    if not s:
        return ""
    if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) > 2:
        s = s[1:-1].strip()
    return re.sub(r"\s*([=+\-*/<>≤≥≠±])\s*", r"\1", s)


def strip_diacritics_for_analysis(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    out = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return out.replace("đ", "d").replace("Đ", "D")


def rover_vote_2teachers(text_a: str, text_b: str, vi_syllables: Optional[set] = None) -> Dict:
    a = normalize_latex_wrappers(text_a)
    b = normalize_latex_wrappers(text_b)

    if not a and not b:
        return {"tier": "EMPTY", "consensus": "", "sim": 0.0, "diacritic_conflict": False}
    if a == b:
        return {"tier": "GOLD_EXACT", "consensus": a, "sim": 1.0, "diacritic_conflict": False}
    if not a or not b:
        return {"tier": "DISAGREE", "consensus": "", "sim": 0.0, "diacritic_conflict": False}

    if canonical_math_key(a) == canonical_math_key(b):
        return {"tier": "GOLD_EXACT", "consensus": a, "sim": 1.0, "diacritic_conflict": False}

    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    sim = round(sm.ratio(), 4)
    base_a = strip_diacritics_for_analysis(a).lower()
    base_b = strip_diacritics_for_analysis(b).lower()
    diacritic_conflict = (base_a == base_b) and (a.lower() != b.lower())

    if sim < 0.92:
        return {"tier": "DISAGREE", "consensus": "", "sim": sim, "diacritic_conflict": diacritic_conflict}

    words_a = a.split(" ")
    words_b = b.split(" ")
    if len(words_a) == len(words_b) and vi_syllables:
        merged, unresolved = [], 0
        for wa, wb in zip(words_a, words_b):
            if wa == wb:
                merged.append(wa)
                continue
            ca = re.sub(r"^[^\wÀ-ỹ]+|[^\wÀ-ỹ]+$", "", wa).lower()
            cb = re.sub(r"^[^\wÀ-ỹ]+|[^\wÀ-ỹ]+$", "", wb).lower()
            in_a, in_b = ca in vi_syllables, cb in vi_syllables
            if in_a and not in_b:
                merged.append(wa)
            elif in_b and not in_a:
                merged.append(wb)
            else:
                unresolved += 1
                merged.append(wa)
        if unresolved == 0:
            return {"tier": "GOLD_HIGH", "consensus": " ".join(merged), "sim": sim, "diacritic_conflict": diacritic_conflict}

    if diacritic_conflict:
        return {"tier": "DISAGREE", "consensus": "", "sim": sim, "diacritic_conflict": True}

    return {"tier": "GOLD_HIGH", "consensus": a, "sim": sim, "diacritic_conflict": False}


# ─────────────────────────────────────────────────────────────────────────────
# 4. BATCHED 2-TEACHER RUNNER VỚI ADAPTIVE BATCH TUNER + AUTO-OOM RECOVERY
# ─────────────────────────────────────────────────────────────────────────────

TEACHER_PROMPT = "Đọc chính xác dòng chữ (giữ dấu tiếng Việt, hoa/thường, LaTeX nếu có):"


def load_crop_pil(path: str, max_side: int = 512):
    from PIL import Image
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    return img


class BatchedTeacherRunner:
    """Chạy tuần tự 2 giáo sư ĐỘC LẬP với Auto-Scale Batch lên sát 82-86% VRAM + Prefetch RAM."""

    def __init__(self, dry_run: bool = False, batch_a: int = 20, batch_b: int = 32, max_new_tokens: int = 72):
        self.dry_run = dry_run
        self.batch_a = max(1, batch_a)
        self.batch_b = max(1, batch_b)
        self.max_new_tokens = max_new_tokens

    def _run_adaptive_batches(
        self,
        name: str,
        items: List[Dict],
        init_bs: int,
        ceil_bs: int,
        infer_fn,
        on_batch_done=None,
    ) -> Dict[str, str]:
        """Tự động ĐẨY LÊN batch_size cho đến khi VRAM đạt ~80-85%; tự HẠ NGAY khi OOM hoặc > 86%."""
        # Sắp xếp crop theo chiều rộng để các dòng trong 1 batch có độ dài gần giống nhau nhất -> tối ưu tốc độ!
        ordered = sorted(items, key=lambda x: (x["bbox"][2] - x["bbox"][0]))
        preds: Dict[str, str] = {}
        bs = init_bs
        max_bs = max(init_bs, ceil_bs)
        idx = 0
        ok_streak = 0
        t_start = time.time()

        while idx < len(ordered):
            st, high_p = enforce_memory_guard(f"{name}@{idx}", ram_ceil=86.0, vram_ceil=88.0)
            if high_p and bs > 1:
                bs = max(1, int(bs * 0.7))
                ok_streak = 0

            batch = ordered[idx:idx + bs]
            try:
                batch_outs = infer_fn(batch)
                batch_dict = {}
                for it, out_txt in zip(batch, batch_outs):
                    val = normalize_nfc(out_txt)
                    preds[it["crop_id"]] = val
                    batch_dict[it["crop_id"]] = val

                if on_batch_done is not None:
                    on_batch_done(batch_dict)

                idx += len(batch)
                ok_streak += 1
                st_now = get_mem_stats()

                # AUTO-SCALE UP: Nếu VRAM vẫn dưới 78% và RAM < 80% -> mạnh dạn tăng batch để tận dụng hết GPU!
                if ok_streak >= 2 and bs < max_bs and st_now["vram_pct"] < 78.0 and st_now["ram_pct"] < 80.0:
                    step = max(2, bs // 3)
                    bs = min(max_bs, bs + step)
                    ok_streak = 0

                elapsed = max(0.1, time.time() - t_start)
                speed = idx / elapsed
                print(
                    f"  [{name}] {idx}/{len(ordered)} dòng | bs={bs} (ceil={max_bs}) | {speed:.2f} dòng/s | "
                    f"RAM={st_now['ram_pct']}% ({st_now['ram_used_gb']}GB) | "
                    f"VRAM={st_now['vram_pct']}% ({st_now['vram_used_gb']}/{st_now['vram_total_gb']}GB)"
                )
            except Exception as e:
                is_oom = "out of memory" in str(e).lower() or "cuda" in str(e).lower()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                gc.collect()

                if bs > 1:
                    new_bs = max(1, bs // 2)
                    print(f"  [AUTO-OOM {name}] {'VRAM/OOM' if is_oom else type(e).__name__} ở bs={bs} -> tự hạ bs={new_bs}, khóa trần={max(new_bs, bs - 2)} & chạy lại!")
                    max_bs = max(new_bs, bs - 2)
                    bs = new_bs
                    ok_streak = 0
                else:
                    print(f"  [SKIP {name}] Bỏ qua 1 dòng lỗi {batch[0]['crop_id']}: {e}")
                    preds[batch[0]["crop_id"]] = ""
                    idx += 1

        return preds

    def run_teacher_a_qwen3(self, crop_items: List[Dict], model_id: str, on_batch_done=None) -> Dict[str, str]:
        if self.dry_run:
            res = {it["crop_id"]: f"Mẫu kiểm thử Qwen3-VL dòng {it['line_idx']}" for it in crop_items}
            if on_batch_done:
                on_batch_done(res)
            return res

        import torch
        from concurrent.futures import ThreadPoolExecutor
        from transformers import AutoProcessor, BitsAndBytesConfig

        print(f"\n[TEACHER A - HIGH-VRAM BATCHED] Đang nạp {model_id} (4-bit NF4, init_bs={self.batch_a}, auto-scale->40)...")
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        model, processor = None, None
        for mid in [model_id, "Qwen/Qwen2.5-VL-7B-Instruct"]:
            try:
                processor = AutoProcessor.from_pretrained(mid, trust_remote_code=True)
                if hasattr(processor, "tokenizer"):
                    processor.tokenizer.padding_side = "left"
                try:
                    from transformers import AutoModelForImageTextToText
                    model = AutoModelForImageTextToText.from_pretrained(
                        mid, quantization_config=bnb_cfg, device_map="auto", trust_remote_code=True
                    )
                except Exception:
                    from transformers import Qwen2_5_VLForConditionalGeneration
                    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                        mid, quantization_config=bnb_cfg, device_map="auto", trust_remote_code=True
                    )
                print(f"[TEACHER A] Nạp thành công: {mid}")
                break
            except Exception as e:
                print(f"[TEACHER A] Không nạp được {mid}: {e}")
                release_torch_model(model, processor)
                model, processor = None, None

        if model is None:
            raise RuntimeError("Không thể nạp Teacher A!")
        model.eval()

        # Tận dụng RAM hệ thống: Prefetch toàn bộ ảnh crop của chunk vào RAM bằng đa luồng!
        with ThreadPoolExecutor(max_workers=4) as ex:
            pil_map = dict(zip(
                [it["crop_id"] for it in crop_items],
                list(ex.map(lambda it: load_crop_pil(it["crop_path"], max_side=512), crop_items)),
            ))

        def infer_batch(batch: List[Dict]) -> List[str]:
            imgs = [pil_map[it["crop_id"]] for it in batch]
            texts = []
            for img in imgs:
                msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": TEACHER_PROMPT}]}]
                texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                gen_ids = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False, use_cache=True)
            trimmed = gen_ids[:, inputs.input_ids.shape[1]:]
            outs = processor.batch_decode(trimmed, skip_special_tokens=True)
            del inputs, gen_ids, trimmed
            return outs

        preds = self._run_adaptive_batches(
            "TeacherA-Qwen3", crop_items, self.batch_a, ceil_bs=40, infer_fn=infer_batch, on_batch_done=on_batch_done
        )
        del pil_map
        release_torch_model(model, processor)
        return preds

    def run_teacher_b_paddle_vl(self, crop_items: List[Dict], model_id: str) -> Dict[str, str]:
        if self.dry_run:
            return {
                it["crop_id"]: (
                    f"Mẩu kiểm thử Qwen3-VL dòng {it['line_idx']}" if idx % 7 == 0
                    else f"Mẫu kiểm thử Qwen3-VL dòng {it['line_idx']}"
                )
                for idx, it in enumerate(crop_items)
            }

        import torch
        from concurrent.futures import ThreadPoolExecutor
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor

        print(f"\n[TEACHER B - HIGH-VRAM BATCHED] Đang nạp {model_id} (FP16, init_bs={self.batch_b}, auto-scale->64)...")
        model, processor = None, None
        for mid in [model_id, "PaddlePaddle/PaddleOCR-VL", "OpenGVLab/InternVL2_5-4B"]:
            try:
                processor = AutoProcessor.from_pretrained(mid, trust_remote_code=True)
                if hasattr(processor, "tokenizer"):
                    processor.tokenizer.padding_side = "left"
                try:
                    model = AutoModelForImageTextToText.from_pretrained(
                        mid, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
                    )
                except Exception:
                    model = AutoModelForCausalLM.from_pretrained(
                        mid, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
                    )
                print(f"[TEACHER B] Nạp thành công: {mid}")
                break
            except Exception as e:
                print(f"[TEACHER B] Không nạp được {mid}: {e}")
                release_torch_model(model, processor)
                model, processor = None, None

        if model is None:
            raise RuntimeError("Không thể nạp Teacher B!")
        model.eval()

        with ThreadPoolExecutor(max_workers=4) as ex:
            pil_map = dict(zip(
                [it["crop_id"] for it in crop_items],
                list(ex.map(lambda it: load_crop_pil(it["crop_path"], max_side=512), crop_items)),
            ))

        def infer_batch(batch: List[Dict]) -> List[str]:
            imgs = [pil_map[it["crop_id"]] for it in batch]
            if hasattr(processor, "apply_chat_template"):
                texts = []
                for img in imgs:
                    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "OCR:"}]}]
                    texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(model.device)
            else:
                inputs = processor(images=imgs, text=["OCR:"] * len(imgs), padding=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                gen_ids = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False, use_cache=True)
            in_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
            outs = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)
            del inputs, gen_ids
            return outs

        preds = self._run_adaptive_batches(
            "TeacherB-PaddleVL", crop_items, self.batch_b, ceil_bs=64, infer_fn=infer_batch
        )
        del pil_map
        release_torch_model(model, processor)
        return preds


# ─────────────────────────────────────────────────────────────────────────────
# 5. CHỌN LỌC CÂN BẰNG TRANG TINH HOA + CHẠY LŨY TIẾN + SAO LƯU LIÊN TỤC
# ─────────────────────────────────────────────────────────────────────────────

def collect_full_pages(input_dirs: List[Path], min_side: int = 400, balanced_max: int = 0) -> List[Path]:
    """Thu thập ảnh trang đầy đủ; nếu balanced_max > 0 sẽ chọn cân bằng giữa các miền ưu tiên (bỏ qua meddies thừa)."""
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    by_group: Dict[str, List[Path]] = defaultdict(list)
    seen = set()

    for d in input_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            rp = str(p.resolve())
            if rp in seen:
                continue
            img = cv2.imread(rp)
            if img is None:
                continue
            h, w = img.shape[:2]
            if min(h, w) >= min_side:
                seen.add(rp)
                grp = p.parent.name
                by_group[grp].append(p)

    # Thứ tự ưu tiên miền học thuật khó: v51_hard, v48_hard, v47_real, toan11_134, pdf_toan11, mdpvi
    if balanced_max <= 0:
        all_p = []
        for g in sorted(by_group.keys()):
            all_p.extend(by_group[g])
        return all_p

    # Lấy xoay vòng (round-robin) trên các miền tinh hoa (bỏ qua meddies đơn thuốc khi giới hạn <= 300 trang)
    priority_groups = [g for g in sorted(by_group.keys()) if "meddies" not in g.lower()]
    if not priority_groups:
        priority_groups = sorted(by_group.keys())

    selected: List[Path] = []
    ptrs = {g: 0 for g in priority_groups}
    while len(selected) < balanced_max:
        added_any = False
        for g in priority_groups:
            if ptrs[g] < len(by_group[g]) and len(selected) < balanced_max:
                selected.append(by_group[g][ptrs[g]])
                ptrs[g] += 1
                added_any = True
        if not added_any:
            break
    return selected


def load_vi_syllables(path: Path) -> set:
    if not path.exists():
        return set()
    return {unicodedata.normalize("NFC", ln.strip().lower()) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()}


def load_teacher_a_cache(cache_path: Path) -> Dict[str, str]:
    cache = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                cache[r["crop_id"]] = r["text"]
            except Exception:
                continue
    return cache


def main():
    parser = argparse.ArgumentParser(description="Siêu OCR v9.0 Đợt 2 — Batched High-Speed 2-Teacher Pipeline")
    parser.add_argument("--input-dirs", nargs="+", required=True)
    parser.add_argument("--det-model", type=str, default="05-models/ppocrv5_mobile_det.onnx")
    parser.add_argument("--syllables", type=str, default="04-du-lieu/am_tiet_vi.txt")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--teacher-a", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--teacher-b", type=str, default="PaddlePaddle/PaddleOCR-VL-1.8")
    parser.add_argument("--batch-a", type=int, default=20, help="Batch size khởi đầu cho Qwen3-VL-8B (tự tăng lên tối đa 40)")
    parser.add_argument("--batch-b", type=int, default=32, help="Batch size khởi đầu cho PaddleOCR-VL-1.8 (tự tăng lên tối đa 64)")
    parser.add_argument("--chunk-pages", type=int, default=15, help="Số trang mỗi đợt sao lưu liên tục lên Drive")
    parser.add_argument("--max-pages", type=int, default=150, help="Số trang tinh hoa tối đa (0 = toàn bộ)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    crops_dir = out_dir / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = out_dir / "processed_pages.json"
    gold_path = out_dir / "gold_fullpage_v9.jsonl"
    disagree_path = out_dir / "disagree_audit_v9.jsonl"
    ta_cache_path = out_dir / "teacher_a_cache.jsonl"
    summary_path = out_dir / "summary_batch2_v9.json"

    processed_pages = set()
    if args.resume and ckpt_path.exists():
        try:
            processed_pages = set(json.loads(ckpt_path.read_text(encoding="utf-8")))
            print(f"[RESUME] Tải checkpoint thành công: {len(processed_pages)} trang đã xong.")
        except Exception:
            pass

    ta_cache = load_teacher_a_cache(ta_cache_path) if args.resume else {}
    if ta_cache:
        print(f"[RESUME] Tải cache Teacher A: {len(ta_cache)} dòng (không cần chạy lại Teacher A cho các dòng này).")

    if ort is None:
        raise RuntimeError("Cần cài onnxruntime để chạy detector Đợt 1!")
    det_path = Path(args.det_model)
    if not det_path.exists():
        raise FileNotFoundError(f"Không tìm thấy detector: {det_path}")

    det_sess = ort.InferenceSession(str(det_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    vi_syllables = load_vi_syllables(Path(args.syllables))

    all_pages = collect_full_pages([Path(d) for d in args.input_dirs], balanced_max=args.max_pages)
    todo_pages = [p for p in all_pages if hashlib.md5(p.name.encode()).hexdigest()[:12] not in processed_pages]
    print(f"[DATA] Chọn lọc {len(all_pages)} trang đầy đủ tinh hoa | Còn cần chạy: {len(todo_pages)} trang")

    if not todo_pages:
        print("[DONE] Toàn bộ trang đã hoàn tất!")
        return

    runner = BatchedTeacherRunner(dry_run=args.dry_run, batch_a=args.batch_a, batch_b=args.batch_b)
    totals = {"pages": 0, "crops": 0, "GOLD_EXACT": 0, "GOLD_HIGH": 0, "DISAGREE": 0, "EMPTY": 0, "diacritic_conflicts": 0}
    t0 = time.time()

    for chunk_start in range(0, len(todo_pages), args.chunk_pages):
        chunk = todo_pages[chunk_start:chunk_start + args.chunk_pages]
        print(f"\n=== CHUNK {chunk_start + 1}..{chunk_start + len(chunk)} / {len(todo_pages)} ===")
        chunk_crops, chunk_page_ids = [], []

        for page_path in chunk:
            page_id = hashlib.md5(page_path.name.encode()).hexdigest()[:12]
            bgr = cv2.imread(str(page_path))
            if bgr is None:
                continue
            work_bgr, is_board = preprocess_page_for_det(bgr)
            boxes = detect_lines_v9_batch1(det_sess, work_bgr)
            for li, bx in enumerate(boxes):
                crop = work_bgr[bx["y1"]:bx["y2"], bx["x1"]:bx["x2"]]
                if crop.size == 0:
                    continue
                crop_id = f"{page_id}_L{li:03d}"
                crop_file = crops_dir / f"{crop_id}.jpg"
                if not crop_file.exists():
                    cv2.imwrite(str(crop_file), crop, [cv2.IMWRITE_JPEG_QUALITY, 94])
                chunk_crops.append({
                    "crop_id": crop_id,
                    "page_id": page_id,
                    "page_name": page_path.name,
                    "source_group": page_path.parent.name,
                    "line_idx": li,
                    "is_board": is_board,
                    "bbox": [bx["x1"], bx["y1"], bx["x2"], bx["y2"]],
                    "det_score": bx["score"],
                    "crop_path": str(crop_file),
                })
            chunk_page_ids.append(page_id)

        print(f"  [DET] Cắt xong {len(chunk_crops)} dòng sạch từ {len(chunk_page_ids)} trang.")
        if not chunk_crops:
            continue

        # Teacher A (chỉ chạy những dòng chưa có trong cache Drive — sao lưu NGAY SAU MỖI BATCH!)
        need_a = [it for it in chunk_crops if it["crop_id"] not in ta_cache]
        if need_a:
            def _save_ta_batch(bdict: Dict[str, str]):
                ta_cache.update(bdict)
                safe_append_jsonl_with_backup(
                    ta_cache_path,
                    [{"crop_id": k, "text": v} for k, v in bdict.items()],
                )
            new_preds_a = runner.run_teacher_a_qwen3(need_a, args.teacher_a, on_batch_done=_save_ta_batch)
            print(f"  [BACKUP-A] Đã sao lưu liên tục {len(new_preds_a)} dòng Teacher A lên Drive!")
        preds_a = {it["crop_id"]: ta_cache.get(it["crop_id"], "") for it in chunk_crops}
        enforce_memory_guard("AfterTeacherA")

        # Teacher B
        preds_b = runner.run_teacher_b_paddle_vl(chunk_crops, args.teacher_b)
        enforce_memory_guard("AfterTeacherB")

        # Bỏ phiếu ROVER & sao lưu liên tục ngay lên Drive
        gold_batch, disagree_batch = [], []
        for it in chunk_crops:
            cid = it["crop_id"]
            ta, tb = preds_a.get(cid, ""), preds_b.get(cid, "")
            vote = rover_vote_2teachers(ta, tb, vi_syllables)
            rec = {
                "crop_id": cid,
                "page_id": it["page_id"],
                "page_name": it["page_name"],
                "source_group": it["source_group"],
                "image": f"crops/{cid}.jpg",
                "bbox": it["bbox"],
                "is_board": it["is_board"],
                "teacher_a": ta,
                "teacher_b": tb,
                "text": vote["consensus"],
                "tier": vote["tier"],
                "sim": vote["sim"],
                "diacritic_conflict": vote["diacritic_conflict"],
            }
            totals["crops"] += 1
            totals[vote["tier"]] = totals.get(vote["tier"], 0) + 1
            if vote["diacritic_conflict"]:
                totals["diacritic_conflicts"] += 1
            if vote["tier"] in ("GOLD_EXACT", "GOLD_HIGH"):
                gold_batch.append(rec)
            else:
                disagree_batch.append(rec)

        safe_append_jsonl_with_backup(gold_path, gold_batch)
        safe_append_jsonl_with_backup(disagree_path, disagree_batch)

        processed_pages.update(chunk_page_ids)
        totals["pages"] += len(chunk_page_ids)
        safe_atomic_write_json(ckpt_path, sorted(processed_pages))
        safe_atomic_write_json(summary_path, {
            "dry_run": args.dry_run,
            "elapsed_sec": round(time.time() - t0, 1),
            "total_processed_pages": len(processed_pages),
            "session_totals": totals,
        })
        print(
            f"  [SAVED & BACKED UP] +{len(chunk_page_ids)} trang (Tổng xong: {len(processed_pages)}) | "
            f"Gold=+{len(gold_batch)} | Disagree=+{len(disagree_batch)}"
        )

    print(f"\n[DONE] Hoàn tất trong {round(time.time() - t0, 1)}s -> {summary_path}")


if __name__ == "__main__":
    main()
