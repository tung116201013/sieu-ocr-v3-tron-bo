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
   - **Thư mục Web `Dobai` trên Drive (`1lVIl7_Hlbl0AOU_Gw8LJieahuvDLFIPr` — CẤM đưa mã nguồn Web/secret lên GitHub):** Phiên API/Chat/Bảo mật lấy mã nguồn web (`index.html`, `api-worker.js`, `cfsync.js`, `SHARED_API.md`) từ thư mục `Dobai`, **cấm sửa 2 thẻ `<script id="ocr-eng">` & `<script id="ocr-post">`**, và **lưu toàn bộ file mã nguồn đã sửa vào thư mục riêng `Dobai/Web_API_Chat_BaoMat_BanSua/` (ID `1xswJbAMm_SGPFqjI28oYnppNWcdGRcI9`)** để người dùng tải về up Cloudflare (không ghi đè trực tiếp `index.html` gốc `1PiNX-IcRa47cvJ8-ICDmvZsrzvaRM6_Y` của phiên OCR; nếu có cập nhật `index.html` chung phải luôn tải bản mới nhất từ Drive trước, kiểm tra `node --check` rồi mới update).

