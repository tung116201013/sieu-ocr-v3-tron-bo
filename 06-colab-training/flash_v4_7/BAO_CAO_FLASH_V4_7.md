# BÁO CÁO HUẤN LUYỆN & ĐỐI CHIẾU FLASH OCR v4.7 (INT8)

- **Thời gian hoàn thành (UTC):** `2026-12-30 07:59:21`
- **Best Epoch:** `3`
- **Kích thước:** FP32 `17.74 MB` | INT8 `6.56 MB`
- **SHA256 INT8:** `777345f719ef39e28eed1154d02d98a54b47d90118a5f96196db83315f4d9de3`

## 1. Bảng so sánh trực tiếp `Flash v4.6 INT8` vs `Flash v4.7 INT8` (CPU ONNX Greedy — y hệt Web)

| Tập kiểm thử | Số dòng | v4.6 CER | v4.7 CER | Đổi CER | v4.6 Lỗi dấu | v4.7 Lỗi dấu | v4.6 WER | v4.7 WER | Tốc độ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `val_real12mon` | 203 | 0.97% | **0.97%** | **+0.00%** | 1.24% | **1.33%** | 4.65% | 4.52% | 25.12 ms |
| `val_toan11` | 200 | 8.67% | **8.67%** | **+0.00%** | 1.88% | **1.83%** | 12.64% | 12.71% | 28.34 ms |
| `val_viethtr` | 200 | 11.20% | **11.17%** | **-0.03%** | 4.37% | **4.30%** | 34.80% | 34.63% | 39.53 ms |
| `val_uit` | 200 | 11.20% | **11.17%** | **-0.03%** | 4.37% | **4.30%** | 34.80% | 34.63% | 33.88 ms |
| `val_vnondb` | 200 | 18.94% | **19.07%** | **+0.13%** | 4.29% | **4.19%** | 52.52% | 52.55% | 28.88 ms |
| `val_synth` | 200 | 0.95% | **0.93%** | **-0.02%** | 1.50% | **1.70%** | 4.65% | 4.29% | 29.58 ms |

## 2. Phân tích trên tập ảnh thật 12 môn (`val_real12mon`, 203 dòng)
- **v4.7 sửa ĐÚNG TUYỆT ĐỐI mà v4.6 sai:** `9` dòng
- **v4.7 bị lệch so với v4.6:** `6` dòng

- ✅ **GOLD:** `Câu 1: Các thiết bị vào - ra trên máy tính là?` | v4.6: `Câu 1: Các thiêt bị vào - ra trên máy tính là?` → **v4.7:** `Câu 1: Các thiết bị vào - ra trên máy tính là?`
- ✅ **GOLD:** `2. Hiện tượng khúc xạ` | v4.6: `2. Hiện tưrợng khúc xạ` → **v4.7:** `2. Hiện tượng khúc xạ`
- ✅ **GOLD:** `Hướng dẫn giải` | v4.6: `Hướng dẫn giảii` → **v4.7:** `Hướng dẫn giải`
- ✅ **GOLD:** `Ý kiến và chữ ký của PHHS` | v4.6: `Ý Kiến và chữ Ký của PHHS` → **v4.7:** `Ý kiến và chữ ký của PHHS`
- ✅ **GOLD:** `ĐỀ SỐ 05` | v4.6: `Đ SỐ 05` → **v4.7:** `ĐỀ SỐ 05`
- ✅ **GOLD:** `C. Bò.` | v4.6: `C. Bà.` → **v4.7:** `C. Bò.`
- ✅ **GOLD:** `individually` | v4.6: `ndividually` → **v4.7:** `individually`
- ✅ **GOLD:** `generate` | v4.6: `gcnerate` → **v4.7:** `generate`
- ✅ **GOLD:** `D. high-tech` | v4.6: `D. high- tech` → **v4.7:** `D. high-tech`
- ⚠️ **GOLD:** `- Đọc đồ thị hàm điều hòa:` | v4.6: `- Đọc đồ thị hàm điều hòa:` → v4.7: `-Đọc đồ thị hàm điều hòa:`
- ⚠️ **GOLD:** `Nguyên liệu` | v4.6: `Nguyên liệu` → v4.7: `Nguyên lệu`
- ⚠️ **GOLD:** `Trang 95` | v4.6: `Trang 95` → v4.7: `Geang 95`
- ⚠️ **GOLD:** `bản chụp căn cước công dân hoặc thẻ căn cước.` | v4.6: `bản chụp căn cước công dân hoặc thẻ căn cước.` → v4.7: `bàn chụp căn cước công dân hoặc thẻ căn cước.`
- ⚠️ **GOLD:** `TÀI LIỆU LƯU HÀNH NỘI BỘ` | v4.6: `TÀI LIỆU LƯU HÀNH NỘI BỘ` → v4.7: `TÀI LIỆU LƯU HÀNH NỘI BQ`
- ⚠️ **GOLD:** `+ Trong khí quyển` | v4.6: `+ Trong khí quyển` → v4.7: `+ Trong khí guyển`
