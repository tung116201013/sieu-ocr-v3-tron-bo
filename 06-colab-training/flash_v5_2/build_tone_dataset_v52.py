#!/usr/bin/env python3
"""
Sinh bộ dữ liệu chuyên trị Dấu Thanh Tiếng Việt (5.000 dòng) cho Flash OCR v5.2:
1. 45% ALL CAPS & Title Case giàu dấu kép (Ắ/Ằ/Ẳ/Ẵ/Ặ, Ế/Ề/Ể/Ễ/Ệ, Ố/Ồ/Ổ/Ỗ/Ộ, Ớ/Ờ/Ở/Ỡ/Ợ, Ứ/Ừ/Ử/Ữ/Ự, Đ)
   - Tên riêng Việt Nam, tiêu đề SGK 12 môn, đề mục, cụm từ Toán/Lý/Hóa/Sử/Địa.
2. 35% Câu văn & cặp tối thiểu giàu dấu hỏi / ngã / nặng / mũ / móc (dễ nhầm dấu nhất).
3. 20% Dòng chữ nhỏ (18-26px) + nền màu kem/vàng/xanh nhạt + nén JPEG nhẹ mô phỏng 1:1 trang PDF SGK.
- Đảm bảo đệm dọc top/bottom >= 5px để TUYỆT ĐỐI không bao giờ cắt cụt dấu thanh của chữ IN HOA.
- Xuất 30 mẫu ngẫu nhiên để Helium QA kiểm duyệt trực quan >= 97%.
"""
import json
import random
import subprocess
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
OUT_DIR = Path("/home/antigravity/flash_v4_train/v52_dataset/tone_caps")
IMG_DIR = OUT_DIR / "crops"
IMG_DIR.mkdir(parents=True, exist_ok=True)

# 14 font tiếng Việt chuẩn SGK (Times/Arial/Serif/Sans, thường/đậm/nghiêng)
FONT_PATHS = [
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]
FONT_PATHS = [p for p in FONT_PATHS if Path(p).exists()]

HARD_TONE_CHARS = set("ảãạẳẵặẩẫậẻẽẹểễệỉĩịỏõọổỗộởỡợủũụửữựỷỹỵẢÃẠẲẴẶẨẪẬẺẼẸỂỄỆỈĨỊỎÕỌỔỖỘỞỠỢỦŨỤỬỮỰỶỸỴắằếềốồớờứừẮẰẾỀỐỒỚỜỨỪđĐ")

HO = ["NGUYỄN", "TRẦN", "LÊ", "PHẠM", "HOÀNG", "HUỲNH", "PHAN", "VŨ", "VÕ", "ĐẶNG", "BÙI", "ĐỖ", "HỒ", "NGÔ", "DƯƠNG", "LÝ", "ĐINH", "ĐOÀN", "TẠ", "TRỊNH", "ĐÀO", "LƯƠNG", "TĂNG", "CUNG", "HÀ"]
DEM = ["VĂN", "THỊ", "HỮU", "ĐỨC", "MINH", "QUỐC", "TUẤN", "MẠNH", "ĐÌNH", "THẾ", "ANH", "QUANG", "HOÀNG", "THANH", "NGỌC", "XUÂN", "HỒNG", "TIẾN", "ĐẠT", "BÁ", "TRỌNG", "CÔNG", "NHẬT", "PHƯƠNG"]
TEN = ["THẮNG", "CƯỜNG", "TẤN", "HIỆN", "HIỂN", "KHOÁI", "KẾ", "SƠN", "HÙNG", "DŨNG", "NGHĨA", "THỊNH", "VƯỢNG", "ĐĂNG", "HẢI", "KHÁNH", "PHÚC", "LỘC", "THỌ", "TÀI", "BÌNH", "TÂM", "NHẪN", "TRÍ", "TUỆ", "HẠNH", "PHƯỢNG", "HƯƠNG", "THẢO", "UYỂN", "QUỲNH", "NGUYỆT", "ÁNH", "ĐẠT", "KIÊN", "BẢO", "LONG", "VĨNH", "CHÍNH", "QUYẾT"]

HEADINGS = [
    "CHƯƠNG I. HÀM SỐ LƯỢNG GIÁC VÀ PHƯƠNG TRÌNH LƯỢNG GIÁC",
    "CHƯƠNG II. DÃY SỐ, CẤP SỐ CỘNG VÀ CẤP SỐ NHÂN",
    "CHƯƠNG III. CÁC SỐ ĐẶC TRƯNG ĐO XU THẾ TRUNG TÂM",
    "CHƯƠNG IV. QUAN HỆ SONG SONG TRONG KHÔNG GIAN",
    "CHƯƠNG V. GIỚI HẠN, HÀM SỐ LIÊN TỤC",
    "BÀI 1. GIÁ TRỊ LƯỢNG GIÁC CỦA GÓC LƯỢNG GIÁC",
    "BÀI 2. CÔNG THỨC LƯỢNG GIÁC VÀ BIẾN ĐỔI",
    "1. GÓC LƯỢNG GIÁC VÀ SỐ ĐO CỦA GÓC LƯỢNG GIÁC",
    "KẾT NỐI TRI THỨC VỚI CUỘC SỐNG",
    "NHÀ XUẤT BẢN GIÁO DỤC VIỆT NAM",
    "ĐỀ KIỂM TRA GIỮA HỌC KỲ I — MÔN TOÁN 11",
    "ĐỀ CƯƠNG ÔN TẬP CUỐI HỌC KỲ II — MÔN VẬT LÝ",
    "PHẦN I. TRẮC NGHIỆM KHÁCH QUAN NHIỀU LỰA CHỌN",
    "PHẦN II. CÂU HỎI ĐÚNG SAI VÀ TRẢ LỜI NGẮN",
    "TỔNG CHỦ BIÊN — ĐỒNG CHỦ BIÊN — TÁC GIẢ",
    "LỜI NÓI ĐẦU — HƯỚNG DẪN SỬ DỤNG SÁCH",
    "PHẢN ỨNG OXI HÓA KHỬ VÀ TỐC ĐỘ PHẢN ỨNG",
    "CẤU TẠO NGUYÊN TỬ VÀ BẢNG TUẦN HOÀN HÓA HỌC",
    "ĐỊNH LUẬT BẢO TOÀN ĐỘNG LƯỢNG VÀ CƠ NĂNG",
    "LỊCH SỬ ĐẤU TRANH GIẢI PHÓNG DÂN TỘC VIỆT NAM",
    "ĐỊA LÝ KINH TẾ — XÃ HỘI CÁC VÙNG TRỌNG ĐIỂM",
    "NGHỊ LUẬN XÃ HỘI VÀ PHÂN TÍCH TÁC PHẨM VĂN HỌC",
    "CẤU TRÚC DỮ LIỆU, GIẢI THUẬT VÀ LẬP TRÌNH",
    "ĐỘ LỆCH PHA GIỮA HAI ĐIỂM TRÊN PHƯƠNG TRUYỀN SÓNG",
    "DAO ĐỘNG ĐIỀU HÒA — CỘNG HƯỞNG CƠ HỌC",
]

CONFUSABLE_PHRASES = [
    "góc lượng giác", "số đo của góc lượng giác", "kết nối tri thức với cuộc sống",
    "tổng chủ biên", "đồng chủ biên", "độ lệch pha", "cộng hưởng cơ học",
    "sửa chữa kỹ thuật", "giải phẫu học", "ngã ngũ rõ ràng", "nghĩ ngợi kỹ lưỡng",
    "sản xuất công nghiệp", "phản ứng hóa học", "dẫn xuất halogen", "đẳng thức lượng giác",
    "phương trình bậc hai", "bất đẳng thức Cô-si", "giới hạn dãy số", "hàm số liên tục",
    "đạo hàm và vi phân", "tích phân xác định", "khối lăng trụ đứng", "hình chóp tứ giác đều",
    "giao tuyến của hai mặt phẳng", "đường thẳng song song", "vuông góc với mặt phẳng",
    "mẫu số liệu ghép nhóm", "xác suất có điều kiện", "biến cố độc lập", "trung vị và tứ phân vị",
    "từ trường cảm ứng", "dòng điện xoay chiều", "suất điện động cảm ứng", "bước sóng ánh sáng",
    "năng lượng liên kết", "hạt nhân nguyên tử", "chất điện li mạnh", "cân bằng hóa học",
    "nồng độ phần trăm", "hiệu suất phản ứng", "nguyên tố chuyển tiếp", "liên kết cộng hóa trị",
    "những tình huống thực tiễn", "mô hình toán học", "giải quyết vấn đề", "phát triển năng lực",
    "chứng minh rằng", "tìm tất cả giá trị", "điều kiện xác định", "tập nghiệm của phương trình",
    "bảng biến thiên", "đồ thị hàm số", "tiệm cận đứng và tiệm cận ngang", "cực đại và cực tiểu",
    "nguyên hàm từng phần", "tọa độ trung điểm", "khoảng cách giữa hai đường thẳng chéo nhau",
    "thể tích khối đa diện", "diện tích xung quanh", "bán kính mặt cầu ngoại tiếp",
    "chuyển động thẳng biến đổi đều", "gia tốc trọng trường", "lực ma sát trượt", "định luật Ôm",
    "bảo vệ môi trường", "phát triển bền vững", "chuyển đổi số quốc gia", "hội nhập quốc tế",
    "cải cách hành chính", "xây dựng đất nước", "truyền thống yêu nước", "đoàn kết dân tộc",
]


def load_hard_syllables(vocab_set):
    p = REPO / "04-du-lieu/am_tiet_vi.txt"
    syls = []
    for l in p.read_text(encoding="utf-8").splitlines():
        w = unicodedata.normalize("NFC", l.strip())
        if len(w) >= 2 and all(ch in vocab_set for ch in w) and any(ch in HARD_TONE_CHARS for ch in w):
            syls.append(w)
    return syls


def make_text_samples(n_total, vocab_set, rng):
    hard_syls = load_hard_syllables(vocab_set)
    samples = []

    # 1. 45% ALL CAPS & Title Case (tên riêng, tiêu đề SGK, cụm từ giàu dấu kép)
    n_caps = int(n_total * 0.45)
    for i in range(n_caps):
        mode = i % 4
        if mode == 0:
            # Danh sách tác giả (giống trang bìa SGK)
            k = rng.randint(2, 4)
            names = [f"{rng.choice(HO)} {rng.choice(DEM)} {rng.choice(TEN)}" for _ in range(k)]
            sep = rng.choice([" - ", " – ", ", "])
            s = sep.join(names)
            if rng.random() < 0.35:
                s += rng.choice([" (Tổng Chủ biên)", " (đồng Chủ biên)", " (Chủ biên)"])
        elif mode == 1:
            # Tiêu đề SGK có biến thể số chương/bài
            base = rng.choice(HEADINGS)
            if rng.random() < 0.5:
                p2 = rng.choice(CONFUSABLE_PHRASES).upper()
                s = f"{base[:38]} - {p2}" if len(base) > 40 else f"{base} ({p2})"
            else:
                s = base
        elif mode == 2:
            # Cụm từ dễ nhầm dấu in HOA toàn bộ
            k = rng.randint(2, 3)
            s = rng.choice([" - ", ", ", ": "]).join(rng.choice(CONFUSABLE_PHRASES).upper() for _ in range(k))
        else:
            # Chuỗi âm tiết giàu dấu kép in HOA (rèn phản xạ dấu kép thuần)
            k = rng.randint(5, 9)
            s = " ".join(rng.choice(hard_syls).upper() for _ in range(k))
        s = unicodedata.normalize("NFC", s.strip())
        if 4 <= len(s) <= 86 and all(ch in vocab_set for ch in s):
            samples.append((s, "caps_tone"))

    # 2. 35% Chữ thường & Title Case giàu dấu hỏi/ngã/nặng/mũ/móc
    n_low = int(n_total * 0.35)
    for i in range(n_low):
        if i % 3 == 0:
            k = rng.randint(2, 4)
            s = rng.choice([", ", "; ", " và ", " của ", " trong "]).join(rng.choice(CONFUSABLE_PHRASES) for _ in range(k))
            s = s[0].upper() + s[1:] + rng.choice([".", "", ":"])
        elif i % 3 == 1:
            # Dạng đề bài Toán/Lý/Hóa
            cno = rng.randint(1, 50)
            p1, p2 = rng.choice(CONFUSABLE_PHRASES), rng.choice(CONFUSABLE_PHRASES)
            s = f"Câu {cno}. Tính {p1} dựa vào {p2} (làm tròn đến chữ số thập phân)."
        else:
            k = rng.randint(6, 11)
            ws = [rng.choice(hard_syls) for _ in range(k)]
            ws[0] = ws[0].capitalize()
            s = " ".join(ws) + rng.choice([".", ",", ""])
        s = unicodedata.normalize("NFC", s.strip())
        if 4 <= len(s) <= 88 and all(ch in vocab_set for ch in s):
            samples.append((s, "lower_tone"))

    # 3. 20% Dòng chữ nhỏ PDF (18-26px) + nền màu SGK
    n_small = n_total - len(samples)
    for i in range(max(0, n_small)):
        if i % 2 == 0:
            k = rng.randint(2, 3)
            s = " - ".join(f"{rng.choice(HO)} {rng.choice(DEM)} {rng.choice(TEN)}" for _ in range(k))
        else:
            k = rng.randint(2, 3)
            s = ", ".join(rng.choice(CONFUSABLE_PHRASES) for _ in range(k))
            s = s[0].upper() + s[1:] + "."
        s = unicodedata.normalize("NFC", s.strip())
        if 4 <= len(s) <= 86 and all(ch in vocab_set for ch in s):
            samples.append((s, "small_pdf"))

    return samples


def render_line(text: str, style: str, rng: random.Random):
    font_path = rng.choice(FONT_PATHS)
    if style == "small_pdf":
        fsize = rng.randint(17, 25)
    elif style == "caps_tone":
        fsize = rng.randint(20, 34)
    else:
        fsize = rng.randint(22, 36)

    font = ImageFont.truetype(font_path, fsize)
    # Measure exact bounding box including top/bottom diacritics
    dummy = Image.new("RGB", (10, 10), (255, 255, 255))
    dd = ImageDraw.Draw(dummy)
    bbox = dd.textbbox((0, 0), text, font=font)
    tw = max(10, bbox[2] - bbox[0])
    th = max(10, bbox[3] - bbox[1])

    pad_x = rng.randint(8, 16)
    pad_top = rng.randint(6, 11)
    pad_bot = rng.randint(6, 11)
    cw = tw + 2 * pad_x
    ch = th + pad_top + pad_bot

    # Background: pure white, SGK cream/yellow, light blue, or subtle gray paper
    bg_type = rng.random()
    if bg_type < 0.55:
        bg = (255, 255, 255)
    elif bg_type < 0.72:
        bg = (rng.randint(248, 255), rng.randint(235, 248), rng.randint(195, 225))  # SGK yellow/cream
    elif bg_type < 0.85:
        bg = (rng.randint(225, 245), rng.randint(238, 250), rng.randint(248, 255))  # light blue
    else:
        g = rng.randint(228, 246)
        bg = (g, g, g)

    # Ink color: dark black, dark blue, dark red, dark green
    ink_type = rng.random()
    if ink_type < 0.78:
        v = rng.randint(0, 42)
        fg = (v, v, v)
    elif ink_type < 0.88:
        fg = (rng.randint(0, 35), rng.randint(35, 85), rng.randint(110, 175))  # dark blue
    elif ink_type < 0.94:
        fg = (rng.randint(120, 185), rng.randint(10, 45), rng.randint(10, 45))  # dark red/brown
    else:
        fg = (rng.randint(10, 40), rng.randint(85, 135), rng.randint(45, 95))  # dark green

    img = Image.new("RGB", (cw, ch), bg)
    draw = ImageDraw.Draw(img)
    draw.text((pad_x - bbox[0], pad_top - bbox[1]), text, font=font, fill=fg)

    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    # Mild realistic PDF/camera degradation (no heavy blur that erases diacritics!)
    if rng.random() < 0.35:
        noise = np.random.normal(0, rng.uniform(1.5, 4.5), bgr.shape).astype(np.float32)
        bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if style == "small_pdf" and rng.random() < 0.45:
        # Simulate slight JPEG compression artifact on PDF text
        ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(72, 88)])
        if ok:
            bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return bgr


def main():
    vocab = set((REPO / "05-models/flash_v5.1_vocab.txt").read_text(encoding="utf-8").splitlines())
    rng = random.Random(5252)
    np.random.seed(5252)

    samples = make_text_samples(5000, vocab, rng)
    records = []
    for idx, (txt, style) in enumerate(samples):
        bgr = render_line(txt, style, rng)
        fn = f"tone52_{idx:05d}.jpg"
        cv2.imwrite(str(IMG_DIR / fn), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        records.append({
            "image": f"imgs/tone52/{fn}",
            "text": txt,
            "style": style,
            "w": int(bgr.shape[1]),
            "h": int(bgr.shape[0]),
        })

    man_p = OUT_DIR / "train_tone_caps_v52.jsonl"
    with man_p.open("w", encoding="utf-8") as fw:
        for r in records:
            fw.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 30 random QA samples for Helium visual inspection
    qa = rng.sample(records, 30)
    qa_p = OUT_DIR / "qa_tone52_30.jsonl"
    with qa_p.open("w", encoding="utf-8") as fw:
        for i, r in enumerate(qa):
            fw.write(json.dumps({
                "idx": i,
                "path": str(IMG_DIR / Path(r["image"]).name),
                "text": r["text"],
                "style": r["style"],
            }, ensure_ascii=False) + "\n")

    print(f"DONE! Generated {len(records)} tone-focused lines -> {man_p}")
    print(f"Saved 30 QA samples -> {qa_p}")


if __name__ == "__main__":
    main()
