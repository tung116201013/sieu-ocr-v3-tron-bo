# BÀN GIAO PHIÊN MỚI — SIÊU OCR v4 (CẬP NHẬT 2026-12-24 — V5)

- **Ngày cập nhật:** 2026-12-24
- **GitHub Repo:** `https://github.com/tung116201013/sieu-ocr-v3-tron-bo` (nhánh `main`)
- **Commit trước file này:** `cdcc990` (`BAN_GIAO_PHIEN_SAU_OCR4_V4.md`)
- **Tài nguyên Google Drive:**
  - Thư mục 9 PDF gốc: `1qxGBnrQ-zFwn2kO787oB4CcEw_QCO_R6`
  - Gói 665 trang scan tách từ 7 PDF (`pdf-dataset-v4-7pdfs.zip`, **469.5 MB**): `1kYqyOgRcwt-SsKPor_u2ZvIak32qpfyx`
- **Toàn bộ script đã lưu sẵn trong repo:** `06-colab-training/ocr_teachers/` (`run_all.py` đã bỏ `LightOnOCR-3-4B`, chỉ chạy **3 model**).
- **Kết quả OCR 3 model đã làm sạch & lưu sẵn trong repo:** `04-du-lieu/ocr-teachers-toan11-20/`

---

## 1. Tiến độ 3 Model Giáo viên trên 20 trang đầu SGK Toán 11 (`0532.png`–`0551.png`)

> **Lưu ý:** Đã loại bỏ `LightOnOCR-3-4B` (nặng 4.9 GB, chậm, `chars=0`). Chỉ dùng **3 model** dưới đây.

| Model | Trạng thái trên `0532.png`–`0551.png` | File đã lưu trên GitHub |
|---|---|---|
| **`PaddleOCR-VL-1.8-BF16`** | **7/20 trang chuẩn** (`0532`–`0538`, đã xóa 13 dòng lỗi `503` cũ) | `04-du-lieu/ocr-teachers-toan11-20/paddleocr_vl_1.8.jsonl` (8 dòng gồm `vietocr_page.jpg`) |
| **`Xiaomi-OCR-0-BF16`** | **7–8/20 trang chuẩn** (`0532`–`0538`, không lỗi, `cjk=0`) | `04-du-lieu/ocr-teachers-toan11-20/xiaomi_ocr_0.jsonl` (9 dòng) |
| **`OXR-1.0-F16`** | Chưa chạy trên Toán 11 (đã test OK 100% trên `vietocr_page.jpg`, `64.35s`, `mean_conf=0.91`) | `04-du-lieu/ocr-teachers-toan11-20/oxr_1.0.jsonl` (1 dòng test) |

---

## 2. Hướng dẫn tiếp tục trên tài khoản Pro (KHÔNG mất tiến độ cũ, KHÔNG viết lại code)

### Bước 1: Clone repo, copy script + kết quả cũ để `resume`
```bash
git clone --depth 1 https://github.com/tung116201013/sieu-ocr-v3-tron-bo.git ~/sieu-ocr-v3-tron-bo
mkdir -p ~/ocr_teachers/models/paddleocr-vl-1.8 ~/ocr_teachers/models/xiaomi-ocr-0 ~/ocr_teachers/models/oxr-1.0 ~/ocr_teachers/input_toan11_20 ~/ocr_teachers/outputs
cp ~/sieu-ocr-v3-tron-bo/06-colab-training/ocr_teachers/*.py ~/ocr_teachers/
cp ~/sieu-ocr-v3-tron-bo/04-du-lieu/ocr-teachers-toan11-20/*.jsonl ~/ocr_teachers/outputs/
pip install -q -U huggingface_hub requests pillow
```

### Bước 2: Build `llama.cpp` (chỉ 2 binary) + tải `PaddleOCR-VL-1.8` & `Xiaomi-OCR-0` (~3.4 GB)
```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git ~/ocr_teachers/llama.cpp
cmake -S ~/ocr_teachers/llama.cpp -B ~/ocr_teachers/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build ~/ocr_teachers/llama.cpp/build --config Release --target llama-server llama-mtmd-cli -j$(nproc)

python3 -c "
from huggingface_hub import hf_hub_download
import os
p = os.path.expanduser('~/ocr_teachers/models/paddleocr-vl-1.8')
for f in ['PaddleOCR-VL-1.8-GGUF.gguf', 'PaddleOCR-VL-1.8-GGUF-mmproj.gguf', 'chat_template.jinja']:
    hf_hub_download('PaddlePaddle/PaddleOCR-VL-1.8-GGUF', f, local_dir=p)
x = os.path.expanduser('~/ocr_teachers/models/xiaomi-ocr-0')
for f in ['Xiaomi-OCR-0.BF16.gguf', 'Xiaomi-OCR-0.mmproj-bf16.gguf']:
    hf_hub_download('prithivMLmods/Xiaomi-OCR-0-GGUF', f, local_dir=x)
"
```

### Bước 3: (Nếu chạy cả `OXR-1.0`) Build `crispembed-cli` + tải `OXR-1.0` (~4.3 GB)
```bash
git clone --depth 1 https://github.com/CrispStrobe/CrispEmbed.git ~/ocr_teachers/CrispEmbed
git -C ~/ocr_teachers/CrispEmbed submodule update --init --recursive
cmake -S ~/ocr_teachers/CrispEmbed -B ~/ocr_teachers/CrispEmbed/build -DCMAKE_BUILD_TYPE=Release
cmake --build ~/ocr_teachers/CrispEmbed/build --target crispembed-cli -j$(nproc)

python3 -c "
from huggingface_hub import hf_hub_download
import os
d = os.path.expanduser('~/ocr_teachers/models/oxr-1.0')
hf_hub_download('cstr/OXR-1.0-GGUF', 'oxr-1.0-f16.gguf', local_dir=d)
hf_hub_download('cstr/OXR-1.0-DFINE-layout-GGUF', 'oxr-1.0-dfine-layout-f32.gguf', local_dir=d)
"
```

### Bước 4: Tải `pdf-dataset-v4-7pdfs.zip` từ Drive, tách `0532.png`–`0551.png`, rồi chạy tiếp (nhớ chạy **trực tiếp**, đừng chạy `nohup` vì máy ảo có thể tự tắt khi idle)
```bash
gdrive readonly download 1kYqyOgRcwt-SsKPor_u2ZvIak32qpfyx -o ~/ocr_teachers/pdf-dataset-v4-7pdfs.zip
python3 -c "
import zipfile, os
with zipfile.ZipFile(os.path.expanduser('~/ocr_teachers/pdf-dataset-v4-7pdfs.zip')) as z:
    for n in sorted(n for n in z.namelist() if any(f'{i:04d}.png' in n for i in range(532, 552))):
        with z.open(n) as s, open(os.path.expanduser(f'~/ocr_teachers/input_toan11_20/{os.path.basename(n)}'), 'wb') as d:
            d.write(s.read())
"
# Chạy tiếp từng model (tự resume, bỏ qua trang đã xong):
python3 ~/ocr_teachers/run_paddle.py --input-dir ~/ocr_teachers/input_toan11_20
python3 ~/ocr_teachers/run_xiaomi.py --input-dir ~/ocr_teachers/input_toan11_20
python3 ~/ocr_teachers/run_oxr.py --input-dir ~/ocr_teachers/input_toan11_20
```

---

## 3. Prompt ngắn gọn dán vào tài khoản Pro mới

```text
Đọc file 01-ban-giao/BAN_GIAO_PHIEN_SAU_OCR4_V5.md trong repo tung116201013/sieu-ocr-v3-tron-bo (nhánh main).
Copy script từ 06-colab-training/ocr_teachers/ và kết quả cũ từ 04-du-lieu/ocr-teachers-toan11-20/ vào ~/ocr_teachers/.
Cài lại 3 model (bỏ LightOnOCR), tải pdf-dataset-v4-7pdfs.zip từ Drive (1kYqyOgRcwt-SsKPor_u2ZvIak32qpfyx), rồi chạy TRỰC TIẾP tiếp các trang còn thiếu trong 20 trang đầu Toán 11 (0532.png–0551.png). Không dùng nohup, không viết lại code.
```
