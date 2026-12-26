---
description: Luật dự án Siêu OCR (gọn tối đa cho Prompt Caching).
---

# Luật Dự Án Siêu OCR

1. **Đồng bộ GitHub + Google Drive 5 TB (1 lệnh, theo mốc):**
   - Mọi file tạo/sửa phải đồng bộ lên GitHub (`tung116201013/sieu-ocr-v3-tron-bo`, nhánh `main`) và Drive 5 TB (`antigravity/`, ID `1qtEX8gVfgEH0-NWrjR6RZwQFSMqaLBQZ`).
   - Gom theo **mốc công việc** rồi chạy **1 lệnh duy nhất**: `python3 00-quan-ly-du-an/sync_all.py -m "<mô tả ngắn>"`.
   - File nặng (> 50 MB: weights, zip, PDF, binary) không đưa vào git; chạy: `python3 00-quan-ly-du-an/sync_all.py --heavy <path> --drive-folder <folder> --no-git` rồi ghi vào `00-quan-ly-du-an/MUC_LUC_BO_CUC_FILE.md`.
2. **Quản lý dự án (`00-quan-ly-du-an/`) — Tiết kiệm token:**
   - Đầu phiên mới chỉ cần đọc `TIEN_DO_VA_DA_LAM.md`; chỉ mở `MO_TA_DU_AN.md`, `YEU_CAU_NGUOI_DUNG.md`, `MUC_LUC_BO_CUC_FILE.md` khi cần tra cứu.
   - Khi cập nhật tài liệu, sửa từng đoạn nhỏ (`replace_file_content`), không viết lại cả file.
3. **Subagent & Vận hành:**
   - Subagent thấp nhất: **Gemini Helium (`Model: "flash"`)**. **Cấm:** `Gemini Hydrogen` (`flash_lite`) và `Claude Sonnet 5.5`. Chỉ dùng `Claude Opus 5.5` / `Gemini Carbon` khi thật sự kẹt.
   - Không dùng `nohup`; sửa lỗi ngay khi gặp; giữ thông báo trung gian ngắn gọn để tiết kiệm hạn mức.
