# BÁO CÁO KẾT QUẢ HUẤN LUYỆN & ĐỐI CHIẾU 3 CHIỀU: FLASH OCR v6.0 + ViToneFix-Tiny (INT8)

- **Thời gian hoàn thành (UTC):** `2026-12-31 03:27:58`
- **Best Epoch Flash v6.0:** `6` / `14`
- **Kích thước:** Flash v6.0 INT8 `9.08 MB` | ViToneFix-Tiny INT8 `1.03 MB`
- **SHA256 Flash v6.0 INT8:** `c6516b5b311129d22cd8445cca18f53f73ec9a1dcdddb3e1afd87c6159e45ad5`
- **SHA256 ViToneFix INT8:** `165c94cf24e0a0a9c50be8cd44032d320e3ae95f06089e26a6d25edb6fbfc15d`

## 1. Bảng so sánh 3 chiều: `v5.2` vs `v6.0` vs `v6.0 + ViToneFix-Tiny` (7 tập CPU ONNX Greedy)

| Tập kiểm thử | Số dòng | v5.2 CER | v6.0 CER | v6.0+TF CER | v5.2 Lỗi dấu | v6.0 Lỗi dấu | v6.0+TF Lỗi dấu | Tốc độ (v6+TF) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `val_v48_hard` | 132 | 13.43% | **12.76%** | **12.50%** | 7.50% | **7.46%** | **6.43%** | 48.66+1.12 ms |
| `val_real12mon` | 203 | 0.88% | **0.68%** | **0.79%** | 1.42% | **0.98%** | **1.42%** | 42.78+1.04 ms |
| `val_toan11` | 200 | 8.51% | **8.46%** | **8.42%** | 1.55% | **1.49%** | **1.43%** | 67.91+1.49 ms |
| `val_viethtr` | 200 | 11.03% | **10.62%** | **10.45%** | 4.44% | **3.97%** | **3.59%** | 70.05+2.76 ms |
| `val_uit` | 200 | 11.03% | **10.62%** | **10.45%** | 4.44% | **3.97%** | **3.59%** | 66.45+3.65 ms |
| `val_vnondb` | 200 | 18.33% | **18.58%** | **18.46%** | 4.35% | **3.89%** | **3.45%** | 51.7+2.83 ms |
| `val_synth` | 200 | 0.66% | **0.73%** | **0.93%** | 1.13% | **1.03%** | **1.60%** | 61.98+2.2 ms |

## 2. Phân tích trên tập KHÓ (`val_v48_hard`: 132 dòng)
- **v6.0 + ViToneFix sửa ĐÚNG TUYỆT ĐỐI mà v5.2 sai:** `4` dòng
- **v6.0 + ViToneFix bị lệch so với v5.2:** `2` dòng

- ✅ **GOLD:** `(k ∈ Z)` | v5.2: `(t ∈ Z)` → v6.0: `(k ∈ Z)` → **v6.0+TF:** `(k ∈ Z)`
- ✅ **GOLD:** `Về Thực Hiện Nghĩa Vụ Tham Gia Công An` | v5.2: `Về Thực Hiện Nghiã Vụ Tham Gia Công An` → v6.0: `Về Thực Hiện Nghiã Vụ Tham Gia Công An` → **v6.0+TF:** `Về Thực Hiện Nghĩa Vụ Tham Gia Công An`
- ✅ **GOLD:** `1 Khái niệm bệnh` | v5.2: `1 Khói niệm bệnh` → v6.0: `1 Khái niệm bệnh` → **v6.0+TF:** `1 Khái niệm bệnh`
- ✅ **GOLD:** `2 sin` | v5.2: `2 sín` → v6.0: `2 sín` → **v6.0+TF:** `2 sin`
- ⚠️ **GOLD:** `I Hai MP Song Song` | v5.2: `I Hai MP Song Song` → v6.0: `I Hai MP Song Song` → v6.0+TF: `I Hải MP Song Song`
- ⚠️ **GOLD:** `Hướng dẫn ôn tập kiểm tra cuối học kỳ I` | v5.2: `Hướng dẫn ôn tập kiểm tra cuối học kỳ I` → v6.0: `Hướng dẫn ôn tập kiểm tra cuối học kỳ l` → v6.0+TF: `Hướng dẫn ôn tập kiểm tra cuối học kỳ l`
