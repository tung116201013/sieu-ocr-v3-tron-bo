---
description: Luật bắt buộc của dự án Siêu OCR — đồng bộ GitHub & Google Drive 5 TB, quản lý tiến độ và tiêu chuẩn vận hành.
---

# Luật Dự Án Siêu OCR (Bắt Buộc Tuân Thủ)

## 1. Luật Đồng Bộ Lưu Trữ (GitHub + Google Drive 5 TB)
- **Mọi file mới tạo hoặc chỉnh sửa** trong dự án đều phải được **lưu trữ và đồng bộ lên cả 2 nơi**:
  1. **GitHub:** repo `tung116201013/sieu-ocr-v3-tron-bo` (nhánh `main`) — chứa toàn bộ mã nguồn, script, tài liệu quản lý, đáp án chuẩn (`.md`), kết quả OCR (`.jsonl`), báo cáo kiểm định (`audit/`), bản vá (`.patch`).
  2. **Google Drive (tài khoản 5 TB):** thư mục gốc **`antigravity`** (ID: `1qtEX8gVfgEH0-NWrjR6RZwQFSMqaLBQZ`) — đồng bộ toàn bộ tài liệu quản lý (`00-quan-ly-du-an/`), mã nguồn/script quan trọng, và **toàn bộ các file nặng không đẩy được lên GitHub** (weights `.gguf` / `.onnx` / `.pt`, bộ ảnh `.zip`, PDF gốc, binary đã biên dịch).
- **Quy tắc phân loại dung lượng:**
  - File text / code / markdown / json / jsonl nhỏ (< 50 MB): đẩy lên **cả GitHub lẫn Google Drive** (vào đúng thư mục con tương ứng trong `antigravity/`).
  - File nhị phân nặng (model weights, dataset zip, PDF lớn, binary build): đẩy lên **Google Drive (`antigravity/`)** và ghi lại vị trí + File ID vào [`00-quan-ly-du-an/MUC_LUC_BO_CUC_FILE.md`](./00-quan-ly-du-an/MUC_LUC_BO_CUC_FILE.md) trên GitHub.
- Không bao giờ để file mới chỉ nằm cục bộ trên máy ảo mà chưa đồng bộ trước khi kết thúc phiên/mốc công việc.

## 2. Luật Quản Lý Dự Án (`00-quan-ly-du-an/`)
Mọi phiên làm việc phải đọc trước và cập nhật sau khi hoàn thành mốc công việc 4 file trong thư mục **`00-quan-ly-du-an/`** (đồng bộ trên cả GitHub và `antigravity/00-quan-ly-du-an/` trên Drive):
1. `MO_TA_DU_AN.md` — Miêu tả tổng quan dự án, mục tiêu và kiến trúc các model.
2. `YEU_CAU_NGUOI_DUNG.md` — Toàn bộ yêu cầu, ràng buộc và luật mới do chủ dự án đặt ra.
3. `TIEN_DO_VA_DA_LAM.md` — Tiến độ hiện tại, lịch sử những việc đã làm, kết quả đo đạc và việc kế tiếp.
4. `MUC_LUC_BO_CUC_FILE.md` — Mục lục và bố cục toàn bộ thư mục/file trên GitHub và Google Drive.

## 3. Luật Chọn Model Subagent & Vận Hành
- **Subagent:** Model thấp nhất được phép dùng là **Gemini Helium (`Model: "flash"`)** trở lên.
- **Cấm tuyệt đối:** Không dùng **Gemini Hydrogen** (`flash_lite`) và **Claude Sonnet 5.5**.
- Chỉ dùng **Claude Opus 5.5** hoặc **Gemini Carbon** khi gặp việc khó mà agent chính không tự xử lý được.
- **Vận hành trên VM:** Không chạy tiến trình OCR bằng `nohup` tách nền; sửa lỗi ngay khi phát hiện model dừng hoặc lỗi; ưu tiên chất lượng dữ liệu huấn luyện lên hàng đầu.
- **Báo cáo:** Giữ thông báo trung gian thật ngắn gọn để tiết kiệm hạn mức; tổng kết đầy đủ bằng bảng ở các mốc lớn.
