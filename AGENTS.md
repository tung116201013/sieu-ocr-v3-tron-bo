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
4. **Chống ghi đè khi chạy 2 phiên song song (OCR vs Web API/AI Chat/Bảo mật):**
   - **Phân vùng thư mục:** Phiên OCR sở hữu `04-du-lieu/`, `05-models/`, `06-colab-training/`, `07-nghien-cuu-khoa-hoc/` và `00-quan-ly-du-an/TIEN_DO_VA_DA_LAM.md`. Phiên Web API/AI Chat/Bảo mật sở hữu riêng **`08-web-api-chat-baomat/`** (ghi tiến độ vào `08-web-api-chat-baomat/TIEN_DO_WEB_API_BAOMAT.md`), **cấm chạm** vào các thư mục OCR.
   - **Git:** Trước khi commit/chạy `sync_all.py`, luôn chạy `git pull --rebase origin main`.
   - **File `index.html` chung trên Drive (`1PiNX-IcRa47cvJ8-ICDmvZsrzvaRM6_Y` — CẤM đưa lên GitHub):** Trước khi sửa **BẮT BUỘC tải bản mới nhất từ Drive** (`gdrive readonly download 1PiNX-IcRa47cvJ8-ICDmvZsrzvaRM6_Y`), chỉ vá đúng vùng mình phụ trách (Phiên OCR chỉ sửa `<script id="ocr-eng">` & `<script id="ocr-post">`; Phiên API/Chat/Bảo mật **cấm sửa 2 thẻ script OCR đó**), kiểm tra `node --check` rồi mới `gdrive mutate update`.

