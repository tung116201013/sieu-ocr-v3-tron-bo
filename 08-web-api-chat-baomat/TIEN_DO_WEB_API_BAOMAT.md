# Tiến Độ & Tài Nguyên Phiên Web API, AI Chat & Bảo Mật (`08-web-api-chat-baomat/`)

## 1. Link & ID Google Drive Cốt Lõi Cho Phiên Này
- **Thư mục mã nguồn Web `Dobai` (đọc để lấy code gốc):**
  - Link: https://drive.google.com/drive/folders/1lVIl7_Hlbl0AOU_Gw8LJieahuvDLFIPr
  - Folder ID: `1lVIl7_Hlbl0AOU_Gw8LJieahuvDLFIPr`
  - Các file mã nguồn chính bên trong:
    - `index.html` (`1PiNX-IcRa47cvJ8-ICDmvZsrzvaRM6_Y`, ~15.6 MB — bản sống hiện tại của Web)
    - `api-worker.js` (`15iVl1y17N-MzKfMDelTGzSMJCTMjnSMi`, ~104 KB — Cloudflare Worker API)
    - `cfsync.js` (`1qtCBnxCg4C_MJJsEAzkMZ_irkAyzPZ2o`, ~163 KB)
    - `SHARED_API.md` (`1oNNVS90g8uWnGzAeO7LI0fF2pb_8v7Ap`, ~1.6 KB)
- **Thư mục RIÊNG để xuất file mã nguồn đã sửa (người dùng tải về up lên Cloudflare):**
  - Tên thư mục: `Dobai/Web_API_Chat_BaoMat_BanSua/`
  - Link: https://drive.google.com/drive/folders/1xswJbAMm_SGPFqjI28oYnppNWcdGRcI9
  - Folder ID: `1xswJbAMm_SGPFqjI28oYnppNWcdGRcI9`
  - **BẮT BUỘC:** Mọi file mã nguồn Web/Worker sau khi phiên này sửa (`index.html`, `api-worker.js`, `cfsync.js`...) đều **upload vào thư mục riêng `1xswJbAMm_SGPFqjI28oYnppNWcdGRcI9`** (không ghi đè trực tiếp `index.html` gốc `1PiNX-IcRa47cvJ8-ICDmvZsrzvaRM6_Y` của phiên OCR để tránh xung đột).
- **Kho Drive 5 TB chung của dự án (`antigravity/`):**
  - Link: https://drive.google.com/drive/folders/1qtEX8gVfgEH0-NWrjR6RZwQFSMqaLBQZ (ID: `1qtEX8gVfgEH0-NWrjR6RZwQFSMqaLBQZ`)

## 2. Quy Tắc Phân Vùng Chống Ghi Đè Phiên OCR
1. Phiên này **CHỈ** tạo/sửa code, tài liệu, ghi chú trong `08-web-api-chat-baomat/` (GitHub).
2. **CẤM chạm** vào `04-du-lieu/`, `05-models/`, `06-colab-training/`, `07-nghien-cuu-khoa-hoc/`, `00-quan-ly-du-an/TIEN_DO_VA_DA_LAM.md`.
3. **CẤM đưa** `index.html`, `api-worker.js` hay bất kỳ token/secret nào lên GitHub công khai.
4. Khi sửa `index.html` (tải bản mới nhất từ `1PiNX-IcRa47cvJ8-ICDmvZsrzvaRM6_Y`), **TUYỆT ĐỐI KHÔNG sửa** 2 khối `<script id="ocr-eng">` và `<script id="ocr-post">` (thuộc phiên OCR); kiểm tra `node --check` rồi tải bản đã sửa lên thư mục `1xswJbAMm_SGPFqjI28oYnppNWcdGRcI9`.
5. Trước khi commit/chạy `sync_all.py`, luôn chạy `git pull --rebase origin main`.

## 3. Trạng Thái
- Đã khởi tạo phân vùng độc lập + tạo sẵn thư mục `Dobai/Web_API_Chat_BaoMat_BanSua/` (`1xswJbAMm_SGPFqjI28oYnppNWcdGRcI9`) trên Google Drive (01/01/2027).
