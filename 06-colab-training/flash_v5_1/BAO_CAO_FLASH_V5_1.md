# BÁO CÁO KẾT QUẢ HUẤN LUYỆN & ĐỐI CHIẾU FLASH OCR v5.1 (INT8)

- **Thời gian hoàn thành (UTC):** `2026-12-30 13:45:41`
- **Best Epoch:** `11` / `12`
- **Kích thước:** FP32 `17.74 MB` | INT8 `6.56 MB`
- **SHA256 INT8:** `2a4d793c0ea479f276e74397471c60ae0b5858d38fcc35e6ba088232d9d56751`

## 1. Bảng so sánh trực tiếp `Flash v5.0 INT8` vs `Flash v5.1 INT8` (7 tập kiểm thử CPU ONNX Greedy)

| Tập kiểm thử | Số dòng | v5.0 CER | v5.1 CER | Đổi CER | v5.0 Lỗi dấu | v5.1 Lỗi dấu | v5.0 WER | v5.1 WER | Tốc độ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `val_v48_hard` | 132 | 14.99% | **13.91%** | **-1.08%** | 8.39% | **8.57%** | 43.65% | 41.58% | 53.06 ms |
| `val_real12mon` | 203 | 1.09% | **0.73%** | **-0.36%** | 1.77% | **1.06%** | 4.77% | 3.23% | 49.05 ms |
| `val_toan11` | 200 | 8.44% | **8.37%** | **-0.07%** | 1.82% | **1.71%** | 11.65% | 11.37% | 66.52 ms |
| `val_viethtr` | 200 | 11.13% | **10.80%** | **-0.33%** | 4.35% | **4.75%** | 34.80% | 33.56% | 69.6 ms |
| `val_uit` | 200 | 11.13% | **10.80%** | **-0.33%** | 4.35% | **4.75%** | 34.80% | 33.56% | 69.96 ms |
| `val_vnondb` | 200 | 18.88% | **18.08%** | **-0.80%** | 4.20% | **4.11%** | 52.74% | 50.94% | 47.41 ms |
| `val_synth` | 200 | 0.90% | **0.82%** | **-0.08%** | 1.34% | **1.34%** | 4.65% | 4.00% | 65.07 ms |

## 2. Phân tích trên tập KHÓ (`val_v48_hard`: Vở viết tay + Bảng xanh, 132 dòng)
- **v5.1 sửa ĐÚNG TUYỆT ĐỐI mà v5.0 sai:** `1` dòng
- **v5.1 bị lệch so với v5.0:** `1` dòng

- ✅ **GOLD:** `Hướng dẫn ôn tập kiểm tra cuối học kỳ I` | v5.0: `Hướng dẫn ôn tập kiểm tra cuối học kỳ l` → **v5.1:** `Hướng dẫn ôn tập kiểm tra cuối học kỳ I`
- ⚠️ **GOLD:** `C. c - d - a - b - e` | v5.0: `C. c - d - a - b - e` → v5.1: `C. c - d -a -b - e`
