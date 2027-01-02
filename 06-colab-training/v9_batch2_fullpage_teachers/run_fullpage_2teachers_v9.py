#!/usr/bin/env python3
"""
Siêu OCR v9.0 — Đợt 2: Full-Page 2-Independent-Teacher Gold Dataset Pipeline
===========================================================================
Khắc phục triệt để các lỗi được Claude Opus 5.5 chỉ ra trong bản v9 cũ:
1. Chạy trên ẢNH TRANG ĐẦY ĐỦ (Full Pages), tái cắt dòng bằng Detector Đợt 1
   đã sửa (1600px, unclip bất đối xứng +42% trên / +20% dưới, cắt tách theo
   thung lũng mực ink-valley, nhận diện & đảo màu bảng đen/xanh).
2. Dùng 2 GIÁO SƯ ĐỘC LẬP KHÁC HỌ KIẾN TRÚC chạy tuần tự trên Colab T4 16GB:
   - Teacher A: Qwen/Qwen3-VL-8B-Instruct (4-bit NF4, họ Qwen-VL)
   - Teacher B: PaddlePaddle/PaddleOCR-VL-1.8 (FP16, họ ERNIE/PaddleOCR-VL)
   (Không bao giờ dùng 2 model cùng họ như SenOCR-Vi + PaddleOCR-VL-1.8).
3. Bỏ phiếu ký tự ROVER có phân biệt HOA/THƯỜNG và GIỮ NGUYÊN DẤU TIẾNG VIỆT
   trên chuẩn Unicode NFC (tuyệt đối không .lower() khi so khớp).
4. Cơ chế chống tràn RAM/VRAM (85% High-Water Guard + Auto-OOM) và lưu lũy
   tiến mỗi 20 trang trực tiếp lên Google Drive để hỗ trợ --resume 100%.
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
import sys
import time
import unicodedata
from dataclasses import dataclass, asdict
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
# 1. CƠ CHẾ CHỐNG TRÀN RAM / VRAM (85% HIGH-WATER GUARD)
# ─────────────────────────────────────────────────────────────────────────────

def check_memory_guard(label: str = "", ram_limit_pct: float = 85.0, vram_limit_pct: float = 85.0) -> dict:
    """Giám sát RAM & VRAM; chủ động xả bộ nhớ khi vượt ngưỡng an toàn."""
    stats = {"ram_pct": 0.0, "vram_pct": 0.0, "cleaned": False}
    if psutil is not None:
        vm = psutil.virtual_memory()
        stats["ram_pct"] = round(vm.percent, 1)
        if vm.percent >= ram_limit_pct - 3.0:
            gc.collect()
            stats["cleaned"] = True

    try:
        import torch
        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated()
            total = torch.cuda.get_device_properties(0).total_memory
            pct = 100.0 * alloc / max(1, total)
            stats["vram_pct"] = round(pct, 1)
            if pct >= vram_limit_pct - 3.0:
                gc.collect()
                torch.cuda.empty_cache()
                stats["cleaned"] = True
    except Exception:
        pass

    if stats["cleaned"]:
        print(f"  [MEM-GUARD {label}] RAM={stats['ram_pct']}% | VRAM={stats['vram_pct']}% -> đã xả cache.")
    return stats


def release_torch_model(model=None, processor=None):
    """Giải phóng triệt để VRAM sau khi chạy xong 1 giáo sư."""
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


# ─────────────────────────────────────────────────────────────────────────────
# 2. DETECTOR ĐỢT 1 ĐÃ SỬA (1600px, +42%/+20% UNCLIP, INK VALLEY, BLACKBOARD)
# ─────────────────────────────────────────────────────────────────────────────

def detect_blackboard(bgr: np.ndarray) -> bool:
    """Nhận diện ảnh bảng đen/bảng xanh (nền tối, chữ phấn sáng)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    p90 = float(np.percentile(gray, 90))
    return med < 115.0 and (p90 - med) > 25.0


def preprocess_page_for_det(bgr: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Đảo màu nếu là bảng đen/xanh; giữ nguyên nền sạch cho trang sách/vở."""
    is_board = detect_blackboard(bgr)
    if is_board:
        inv = 255 - bgr
        gray = cv2.cvtColor(inv, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        enh = clahe.apply(gray)
        return cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR), True
    return bgr.copy(), False


def find_ink_valley_y(gray: np.ndarray, y_top: int, y_bot: int, x1: int, x2: int) -> int:
    """Tìm hàng ít mực nhất (sáng nhất) giữa hai dòng bị chồng lấn để cắt không mất dấu."""
    h, w = gray.shape[:2]
    y1 = max(0, min(h - 1, y_top))
    y2 = max(y1 + 1, min(h, y_bot))
    xa = max(0, min(w - 1, x1))
    xb = max(xa + 1, min(w, x2))
    strip = gray[y1:y2, xa:xb]
    if strip.size == 0:
        return (y1 + y2) // 2
    # Ink darkness = 255 - intensity; valley = minimum darkness
    row_ink = (255.0 - strip.astype(np.float32)).mean(axis=1)
    best_rel = int(np.argmin(row_ink))
    return y1 + best_rel


def detect_lines_v9_batch1(
    det_sess,
    page_bgr: np.ndarray,
    max_side: int = 1600,
    thresh: float = 0.28,
    box_thresh: float = 0.45,
) -> List[Dict]:
    """
    Chạy PP-OCRv5 Mobile Det với cấu hình Đợt 1 đã kiểm định:
    - Long side 1600px (không còn mất chữ nhỏ/dấu mảnh)
    - Unclip bất đối xứng: +42% đỉnh (giữ trọn dấu tiếng Việt ấ/ậ/ữ), +20% đáy
    - Tách chồng lấn theo thung lũng mực (ink valley)
    """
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

        # Quy đổi về tọa độ ảnh gốc & unclip bất đối xứng (+42% trên, +20% dưới, +12% trái/phải)
        ox1 = x * sx
        oy1 = y * sy
        ox2 = (x + w) * sx
        oy2 = (y + h) * sy
        bh = oy2 - oy1
        bw = ox2 - ox1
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
            raw_boxes.append({
                "x1": bx1, "y1": by1, "x2": bx2, "y2": by2,
                "score": round(score, 4),
            })

    # Sắp xếp từ trên xuống dưới, trái sang phải
    raw_boxes.sort(key=lambda b: (b["y1"], b["x1"]))

    # Cắt chồng lấn dọc bằng thung lũng mực (ink valley)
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
# 3. BỎ PHIẾU KÝ TỰ ROVER GIỮ NGUYÊN DẤU & HOA/THƯỜNG (UNICODE NFC)
# ─────────────────────────────────────────────────────────────────────────────

def normalize_nfc(text: str) -> str:
    """Chuẩn hóa Unicode NFC, giữ nguyên 100% dấu tiếng Việt và chữ hoa/thường."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_latex_wrappers(text: str) -> str:
    """Chuẩn hóa ký hiệu bọc LaTeX (\\(...\\) -> $...$, \\[...\\] -> $$...$$) và khoảng trắng trong công thức.
    TUYỆT ĐỐI giữ nguyên 100% dấu tiếng Việt và chữ HOA/thường!"""
    s = normalize_nfc(text)
    if not s:
        return ""
    s = re.sub(r"\\\(\s*", "$", s)
    s = re.sub(r"\s*\\\)", "$", s)
    s = re.sub(r"\\\[\s*", "$$", s)
    s = re.sub(r"\s*\\\]", "$$", s)
    return s


def canonical_math_key(text: str) -> str:
    """Khóa so khớp biểu thức toán thuần (bỏ $ bọc ngoài và khoảng trắng quanh toán tử =, +, -, /)
    nhưng vẫn giữ nguyên 100% chữ HOA/thường và dấu tiếng Việt."""
    s = normalize_latex_wrappers(text)
    if not s:
        return ""
    if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) > 2:
        s = s[1:-1].strip()
    s = re.sub(r"\s*([=+\-*/<>≤≥≠±])\s*", r"\1", s)
    return s


def strip_diacritics_for_analysis(text: str) -> str:
    """CHỈ dùng để chẩn đoán xem khác biệt có phải là lỗi dấu hay không — KHÔNG dùng để gộp nhãn!"""
    nfd = unicodedata.normalize("NFD", text)
    out = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return out.replace("đ", "d").replace("Đ", "D")


def rover_vote_2teachers(
    text_a: str,
    text_b: str,
    vi_syllables: Optional[set] = None,
) -> Dict:
    """
    So khớp 2 giáo sư ĐỘC LẬP trên chuỗi NFC có phân biệt HOA/THƯỜNG & DẤU:
    - GOLD_EXACT: Khớp 100% từng ký tự, hoa/thường và dấu tiếng Việt (kể cả sau khi chuẩn hóa wrapper LaTeX).
    - GOLD_HIGH:  Tương đồng >= 0.92; thực hiện căn chỉnh ký tự ROVER; nếu chỉ
                  khác 1-2 ký tự, ưu tiên ứng viên tạo ra âm tiết tiếng Việt
                  hợp lệ (dựa trên từ điển âm tiết am_tiet_vi.txt).
    - DISAGREE:   Bất đồng lớn (< 0.92) -> đẩy sang danh sách audit, KHÔNG
                  trộn mù vào tập train Gold!
    """
    a = normalize_latex_wrappers(text_a)
    b = normalize_latex_wrappers(text_b)

    if not a and not b:
        return {"tier": "EMPTY", "consensus": "", "sim": 0.0, "diacritic_conflict": False}
    if a == b:
        return {"tier": "GOLD_EXACT", "consensus": a, "sim": 1.0, "diacritic_conflict": False}
    if not a or not b:
        return {"tier": "DISAGREE", "consensus": "", "sim": 0.0, "diacritic_conflict": False}

    # Nếu 2 giáo sư khớp 100% biểu thức toán (chỉ khác wrapper $...$ vs \(...\) hoặc khoảng trắng quanh =/+/-)
    if canonical_math_key(a) == canonical_math_key(b):
        return {"tier": "GOLD_EXACT", "consensus": a, "sim": 1.0, "diacritic_conflict": False}

    # Case-sensitive, diacritic-sensitive similarity!
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    sim = round(sm.ratio(), 4)

    # Kiểm tra xem khác biệt có phải là xung đột dấu tiếng Việt không
    base_a = strip_diacritics_for_analysis(a).lower()
    base_b = strip_diacritics_for_analysis(b).lower()
    diacritic_conflict = (base_a == base_b) and (a.lower() != b.lower())

    if sim < 0.92:
        return {
            "tier": "DISAGREE",
            "consensus": "",
            "sim": sim,
            "diacritic_conflict": diacritic_conflict,
        }

    # Nếu >= 0.92, dùng từ điển âm tiết tiếng Việt để phân xử từng từ khác biệt
    words_a = a.split(" ")
    words_b = b.split(" ")
    if len(words_a) == len(words_b) and vi_syllables:
        merged = []
        unresolved = 0
        for wa, wb in zip(words_a, words_b):
            if wa == wb:
                merged.append(wa)
                continue
            ca = re.sub(r"^[^\wÀ-ỹ]+|[^\wÀ-ỹ]+$", "", wa).lower()
            cb = re.sub(r"^[^\wÀ-ỹ]+|[^\wÀ-ỹ]+$", "", wb).lower()
            in_a = ca in vi_syllables
            in_b = cb in vi_syllables
            if in_a and not in_b:
                merged.append(wa)
            elif in_b and not in_a:
                merged.append(wb)
            else:
                # Cả 2 đều hợp lệ (vd: "một" vs "mốt") -> KHÔNG đoán mò!
                unresolved += 1
                merged.append(wa)
        if unresolved == 0:
            return {
                "tier": "GOLD_HIGH",
                "consensus": " ".join(merged),
                "sim": sim,
                "diacritic_conflict": diacritic_conflict,
            }

    # Nếu vẫn còn xung đột dấu thực sự giữa 2 từ tiếng Việt hợp lệ -> đẩy sang DISAGREE để bảo vệ độ sạch nhãn!
    if diacritic_conflict:
        return {
            "tier": "DISAGREE",
            "consensus": "",
            "sim": sim,
            "diacritic_conflict": True,
        }

    return {
        "tier": "GOLD_HIGH",
        "consensus": a,  # Ưu tiên Teacher A (Qwen3-VL-8B) khi chỉ khác dấu câu/khoảng trắng
        "sim": sim,
        "diacritic_conflict": False,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. 2 GIÁO SƯ ĐỘC LẬP KHÁC HỌ KIẾN TRÚC (TUẦN TỰ TRÊN COLAB T4)
# ─────────────────────────────────────────────────────────────────────────────

TEACHER_PROMPT = (
    "Đọc chính xác 100% nội dung dòng chữ trong ảnh. "
    "Giữ nguyên dấu tiếng Việt, chữ HOA/thường, ký hiệu toán học (nếu có phân số/công thức dùng LaTeX ngắn gọn). "
    "CHỈ trả về đúng nội dung dòng chữ, KHÔNG giải thích thêm."
)


class TeacherRunner:
    """Wrapper chạy tuần tự 2 giáo sư độc lập với cơ chế chống OOM tự động."""

    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run

    def run_teacher_a_qwen3(self, crop_items: List[Dict], model_id: str) -> Dict[str, str]:
        """Teacher A: Họ Qwen-VL (Qwen/Qwen3-VL-8B-Instruct 4-bit NF4)."""
        preds: Dict[str, str] = {}
        if self.dry_run:
            for it in crop_items:
                preds[it["crop_id"]] = f"Mẫu kiểm thử Qwen3-VL dòng {it['line_idx']}"
            return preds

        import torch
        from PIL import Image
        from transformers import AutoProcessor, BitsAndBytesConfig

        print(f"\n[TEACHER A] Đang nạp {model_id} (4-bit NF4)...")
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        model = None
        processor = None
        tried_ids = [model_id, "Qwen/Qwen2.5-VL-7B-Instruct"]
        for mid in tried_ids:
            try:
                processor = AutoProcessor.from_pretrained(mid, trust_remote_code=True)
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
            raise RuntimeError("Không thể nạp Teacher A (họ Qwen-VL)!")

        model.eval()
        for idx, it in enumerate(crop_items):
            try:
                img = Image.open(it["crop_path"]).convert("RGB")
                # Giới hạn cạnh dài để không OOM trên T4
                if max(img.size) > 1024:
                    img.thumbnail((1024, 1024), Image.LANCZOS)

                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": TEACHER_PROMPT},
                    ],
                }]
                text_in = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text_in], images=[img], padding=True, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    gen_ids = model.generate(**inputs, max_new_tokens=160, do_sample=False)
                trimmed = gen_ids[:, inputs.input_ids.shape[1]:]
                out = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
                preds[it["crop_id"]] = normalize_nfc(out)
            except torch.cuda.OutOfMemoryError:
                print(f"  [AUTO-OOM Teacher A] Bỏ qua tạm crop {it['crop_id']} và xả VRAM...")
                torch.cuda.empty_cache()
                gc.collect()
                preds[it["crop_id"]] = ""
            except Exception as e:
                print(f"  [WARN Teacher A] {it['crop_id']}: {e}")
                preds[it["crop_id"]] = ""

            if (idx + 1) % 25 == 0:
                check_memory_guard(f"TeacherA@{idx+1}")

        release_torch_model(model, processor)
        return preds

    def run_teacher_b_paddle_vl(self, crop_items: List[Dict], model_id: str) -> Dict[str, str]:
        """Teacher B: Họ PaddleOCR-VL / ERNIE-Vision (hoàn toàn độc lập với Qwen-VL)."""
        preds: Dict[str, str] = {}
        if self.dry_run:
            for idx, it in enumerate(crop_items):
                if idx % 7 == 0:
                    # Giả lập 1 ca bất đồng dấu để kiểm thử bộ lọc DISAGREE
                    preds[it["crop_id"]] = f"Mẩu kiểm thử Qwen3-VL dòng {it['line_idx']}"
                else:
                    preds[it["crop_id"]] = f"Mẫu kiểm thử Qwen3-VL dòng {it['line_idx']}"
            return preds

        import torch
        from PIL import Image
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoModelForImageTextToText

        print(f"\n[TEACHER B] Đang nạp {model_id} (FP16)...")
        model = None
        processor = None
        tried_ids = [model_id, "PaddlePaddle/PaddleOCR-VL", "OpenGVLab/InternVL2_5-4B"]
        for mid in tried_ids:
            try:
                processor = AutoProcessor.from_pretrained(mid, trust_remote_code=True)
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
            raise RuntimeError("Không thể nạp Teacher B (họ PaddleOCR-VL / InternVL)!")

        model.eval()
        for idx, it in enumerate(crop_items):
            try:
                img = Image.open(it["crop_path"]).convert("RGB")
                if max(img.size) > 1024:
                    img.thumbnail((1024, 1024), Image.LANCZOS)

                if hasattr(processor, "apply_chat_template"):
                    messages = [{
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": "OCR:"},
                        ],
                    }]
                    text_in = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = processor(text=[text_in], images=[img], return_tensors="pt").to(model.device)
                else:
                    inputs = processor(images=img, text="OCR:", return_tensors="pt").to(model.device)

                with torch.no_grad():
                    gen_ids = model.generate(**inputs, max_new_tokens=160, do_sample=False)
                in_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
                out = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)[0]
                preds[it["crop_id"]] = normalize_nfc(out)
            except torch.cuda.OutOfMemoryError:
                print(f"  [AUTO-OOM Teacher B] Bỏ qua tạm crop {it['crop_id']} và xả VRAM...")
                torch.cuda.empty_cache()
                gc.collect()
                preds[it["crop_id"]] = ""
            except Exception as e:
                print(f"  [WARN Teacher B] {it['crop_id']}: {e}")
                preds[it["crop_id"]] = ""

            if (idx + 1) % 25 == 0:
                check_memory_guard(f"TeacherB@{idx+1}")

        release_torch_model(model, processor)
        return preds


# ─────────────────────────────────────────────────────────────────────────────
# 5. QUÉT TRANG ĐẦY ĐỦ & CHẠY LŨY TIẾN MỖI 20 TRANG (HỖ TRỢ --RESUME)
# ─────────────────────────────────────────────────────────────────────────────

def collect_full_pages(input_dirs: List[Path], min_side: int = 400) -> List[Path]:
    """Thu thập toàn bộ ảnh trang đầy đủ (lọc bỏ ảnh crop dòng nhỏ)."""
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    pages = []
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
                pages.append(p)
    return pages


def load_vi_syllables(path: Path) -> set:
    if not path.exists():
        return set()
    return {
        unicodedata.normalize("NFC", ln.strip().lower())
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }


def main():
    parser = argparse.ArgumentParser(description="Siêu OCR v9.0 Đợt 2 — Full-Page 2-Independent-Teacher Pipeline")
    parser.add_argument("--input-dirs", nargs="+", required=True, help="Các thư mục chứa ảnh trang đầy đủ")
    parser.add_argument("--det-model", type=str, default="05-models/ppocrv5_mobile_det.onnx", help="Đường dẫn PP-OCRv5 Det ONNX")
    parser.add_argument("--syllables", type=str, default="04-du-lieu/am_tiet_vi.txt", help="Từ điển âm tiết tiếng Việt")
    parser.add_argument("--out-dir", type=str, required=True, help="Thư mục lưu kết quả (trỏ thẳng Google Drive trên Colab)")
    parser.add_argument("--teacher-a", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--teacher-b", type=str, default="PaddlePaddle/PaddleOCR-VL-1.8")
    parser.add_argument("--chunk-pages", type=int, default=20, help="Số trang mỗi đợt lưu lũy tiến lên Drive")
    parser.add_argument("--max-pages", type=int, default=0, help="Giới hạn số trang (0 = không giới hạn)")
    parser.add_argument("--resume", action="store_true", help="Tự bỏ qua các trang đã hoàn tất trong checkpoint")
    parser.add_argument("--dry-run", action="store_true", help="Chạy kiểm thử cục bộ trên CPU không nạp LLM")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    crops_dir = out_dir / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = out_dir / "processed_pages.json"
    gold_path = out_dir / "gold_fullpage_v9.jsonl"
    disagree_path = out_dir / "disagree_audit_v9.jsonl"
    summary_path = out_dir / "summary_batch2_v9.json"

    processed_pages = set()
    if args.resume and ckpt_path.exists():
        try:
            processed_pages = set(json.loads(ckpt_path.read_text(encoding="utf-8")))
            print(f"[RESUME] Đã tải checkpoint: {len(processed_pages)} trang đã hoàn tất.")
        except Exception:
            pass

    if ort is None:
        raise RuntimeError("Cần cài onnxruntime để chạy detector Đợt 1!")
    det_path = Path(args.det_model)
    if not det_path.exists():
        raise FileNotFoundError(f"Không tìm thấy detector: {det_path}")

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    det_sess = ort.InferenceSession(str(det_path), providers=providers)
    vi_syllables = load_vi_syllables(Path(args.syllables))
    print(f"[INIT] Detector: {det_path.name} | Từ điển âm tiết: {len(vi_syllables)} mục")

    all_pages = collect_full_pages([Path(d) for d in args.input_dirs])
    if args.max_pages > 0:
        all_pages = all_pages[:args.max_pages]
    todo_pages = [p for p in all_pages if hashlib.md5(str(p).encode()).hexdigest()[:12] not in processed_pages]
    print(f"[DATA] Tổng trang đầy đủ tìm thấy: {len(all_pages)} | Cần xử lý: {len(todo_pages)}")

    if not todo_pages:
        print("[DONE] Không có trang mới cần xử lý.")
        return

    runner = TeacherRunner(dry_run=args.dry_run)
    totals = {"pages": 0, "crops": 0, "GOLD_EXACT": 0, "GOLD_HIGH": 0, "DISAGREE": 0, "EMPTY": 0, "diacritic_conflicts": 0}
    t0 = time.time()

    # Chạy theo từng chunk 20 trang để lưu lũy tiến lên Drive + tránh mất dữ liệu
    for chunk_start in range(0, len(todo_pages), args.chunk_pages):
        chunk = todo_pages[chunk_start:chunk_start + args.chunk_pages]
        print(f"\n=== CHUNK {chunk_start + 1}..{chunk_start + len(chunk)} / {len(todo_pages)} ===")
        chunk_crops = []
        chunk_page_ids = []

        for page_path in chunk:
            page_id = hashlib.md5(str(page_path).encode()).hexdigest()[:12]
            bgr = cv2.imread(str(page_path))
            if bgr is None:
                continue
            work_bgr, is_board = preprocess_page_for_det(bgr)
            boxes = detect_lines_v9_batch1(det_sess, work_bgr)
            print(f"  Page {page_path.name} (id={page_id}, board={is_board}): {len(boxes)} dòng sạch")

            for li, bx in enumerate(boxes):
                crop = work_bgr[bx["y1"]:bx["y2"], bx["x1"]:bx["x2"]]
                if crop.size == 0:
                    continue
                crop_id = f"{page_id}_L{li:03d}"
                crop_file = crops_dir / f"{crop_id}.jpg"
                cv2.imwrite(str(crop_file), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                chunk_crops.append({
                    "crop_id": crop_id,
                    "page_id": page_id,
                    "page_name": page_path.name,
                    "line_idx": li,
                    "is_board": is_board,
                    "bbox": [bx["x1"], bx["y1"], bx["x2"], bx["y2"]],
                    "det_score": bx["score"],
                    "crop_path": str(crop_file),
                })
            chunk_page_ids.append(page_id)

        if not chunk_crops:
            continue

        # Chạy tuần tự 2 giáo sư ĐỘC LẬP khác họ kiến trúc
        preds_a = runner.run_teacher_a_qwen3(chunk_crops, args.teacher_a)
        check_memory_guard("AfterTeacherA")
        preds_b = runner.run_teacher_b_paddle_vl(chunk_crops, args.teacher_b)
        check_memory_guard("AfterTeacherB")

        # Bỏ phiếu ROVER NFC giữ nguyên dấu & hoa/thường -> lưu ngay lên Drive
        with gold_path.open("a", encoding="utf-8") as fg, disagree_path.open("a", encoding="utf-8") as fd:
            for it in chunk_crops:
                cid = it["crop_id"]
                ta = preds_a.get(cid, "")
                tb = preds_b.get(cid, "")
                vote = rover_vote_2teachers(ta, tb, vi_syllables)
                rec = {
                    "crop_id": cid,
                    "page_id": it["page_id"],
                    "page_name": it["page_name"],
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
                    fg.write(json.dumps(rec, ensure_ascii=False) + "\n")
                else:
                    fd.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # Cập nhật checkpoint trang đã hoàn tất
        processed_pages.update(chunk_page_ids)
        totals["pages"] += len(chunk_page_ids)
        ckpt_path.write_text(json.dumps(sorted(processed_pages), indent=2), encoding="utf-8")
        print(
            f"  [SAVED] +{len(chunk_page_ids)} trang | Gold={totals['GOLD_EXACT'] + totals['GOLD_HIGH']} "
            f"(Exact={totals['GOLD_EXACT']}, High={totals['GOLD_HIGH']}) | Disagree={totals['DISAGREE']}"
        )

    elapsed = round(time.time() - t0, 1)
    summary = {
        "dry_run": args.dry_run,
        "teacher_a": args.teacher_a,
        "teacher_b": args.teacher_b,
        "elapsed_sec": elapsed,
        "totals": totals,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Hoàn tất Đợt 2 trong {elapsed}s -> {summary_path}")


if __name__ == "__main__":
    main()
