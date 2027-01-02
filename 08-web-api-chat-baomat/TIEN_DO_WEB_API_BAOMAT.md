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
- **01/01/2027 — Tích hợp nhà cung cấp CodexToken (`ct:`):**
  - Cập nhật tài liệu nhà cung cấp trong thư mục `Key api/Các nhà cung cấp` (`1panCG5JQeC-PzVxQcahyJyFtOHxKE5CW`).
  - Thêm `EXP.ct`, `EXK.ct`, `exThinkKw` (`reasoning_effort`), màu khóa và 17 regex tiền tố `ct:` vào `index.html` (giữ nguyên tuyệt đối `<script id="ocr-eng">` và `<script id="ocr-post">`), cùng route dự phòng `/px/ct` vào `api-worker.js`.
  - Đã kiểm tra `node --check` đạt 100% (66/66 khối `<script>` JS + `api-worker.js`) và test thực tế `GET /v1/models` (13 model, 1M context) + `POST /v1/chat/completions` (streaming, CORS `*`, `reasoning_effort`).
  - Đã upload `index.html` và `api-worker.js` bản sửa vào thư mục `Dobai/Web_API_Chat_BaoMat_BanSua/` (`1xswJbAMm_SGPFqjI28oYnppNWcdGRcI9`) để tải về deploy Cloudflare.
- **01/01/2027 — Triển khai Bảo mật Toàn diện & Hệ thống API Gateway v2 (LIVE trên Cloudflare):**
  - **Backend (`tung116201013/dobai-api` → tự deploy lên `dobai-api.bh13.workers.dev`):**
    - Thêm `gw-profiles.js` (hồ sơ chuẩn hóa 26 nhà cung cấp API theo tài liệu Drive: múi giờ reset `PT`/`UTC`/`VN23`/`MONTHLY`, model sống Groq/CF/Pollinations/Netlify 1, bảo vệ CodexToken sàn `300.000` token + cấm auto-probe + `GET /gw/ct/usage` 0 token, Exa `type: "lite"`, Jina cache 6h, Pixabay cache 24h, Unsplash `trackDl` server-side, Cloudmersive chặn `>3.5 MB`).
    - Thêm `gw-engine.js` (Key Vault mã hóa **AES-256-GCM** bằng secret `VAULT_MASTER_KEY`, Smart Scheduler v2 chấm điểm đa tiêu chí + Circuit Breaker 4 cấp + Server-Side Failover, Zero-Latency SSE/JSON Telemetry ghi 5 bảng D1 mới `api_keys_vault`, `api_key_state`, `api_req_log`, `api_stats_hourly`, `api_user_quota`).
    - Siết Strict CORS theo `SITE_ORIGIN` (chặn `403` origin lạ, bỏ `withStar()` trên `/px/`), bắt buộc đăng nhập cho `/gw/*` & `POST /api/shared/*`, sửa lỗi chèn trùng `sobs`, thêm binding `AI` vào `wrangler.jsonc`.
    - Đã nạp `VAULT_MASTER_KEY` (Worker `secret_text`) và mã hóa AES-256-GCM toàn bộ **38/38 khóa API** vào D1 `dobai-db`.
  - **Frontend Zero-Secret (`Dobai/Web_API_Chat_BaoMat_BanSua/index.html`, ID `1wNbUVMdu3Kj8-Y5TMdQM11gktRLJZcpw`):**
    - Cắt sạch **37/37 khóa API** ngoài vùng OCR (giữ nguyên 100% SHA-256 của `<script id="ocr-eng">` và `<script id="ocr-post">`; riêng `LY.key` nằm trong `ocr-eng` để phiên OCR xử lý theo luật phân vùng).
    - Trỏ toàn bộ API về `/gw/*`, gắn **Trung tâm API & Key Vault v2** (`window.DOBAI_GW_V2.open()`), pass `node --check` 67/67 khối JS.
- **01/01/2027 — Nâng cấp Thống kê Hạn mức API Toàn diện v3 + Lưu Full Request/Response + Tích hợp mục con Netlify 1 (LIVE trên cả `dobai` và `dobai-api`):**
  - Thêm bảng D1 `api_req_payloads` (cắt chunk 600KB + tự động ẩn key bí mật) và các cột `feature`, `req_bytes`, `resp_bytes`, `summary`, `user_email` vào `api_req_log`; ghi nhận mọi lượt gọi qua `/gw/*`, `/cf/*`, `/nl/*`, `/pk/*`, `/br` (kể cả gom nội dung SSE stream ở 0ms độ trễ).
  - Phân quyền chặt trên `/api/telemetry/{summary,logs,log/:id,nl1}`: tài khoản thường chỉ xem dữ liệu của chính mình (`WHERE uid=?`), Admin/Founder xem toàn hệ thống, lọc từng tài khoản và quản lý Key Vault.
  - Xây lại giao diện 7 tab (Tổng quan + biểu đồ, 26 Nhà cung cấp, Theo Model, Theo Chức năng, Nhật ký Yêu cầu & Kết quả toàn văn, mục con **Netlify 1**, và Quản trị Tài khoản & Key Vault); nối thẳng vào nút **📊 Thống kê khóa & hạn mức** (`KSTUI.show`) và **📊 Thống kê N1** (`NL1_STATS.open`), deploy trực tiếp lên `https://dobai.bh13.workers.dev`.
- **02/01/2027 — Triển khai Giao diện Đại Dương Toàn Web + Màn Đăng nhập Đại Dương v8 (LIVE trên Cloudflare qua Wrangler chính chủ):**
  - **Màn Đăng nhập Đại Dương v8 (`/dobai-ocean-login.html`, Drive ID `13Kr9bl9OUhHwCPmJc9fMtKWh2VXPi4Jt`):** Dựng bằng **Astra 6.3**, bỏ hoàn toàn lưới pixel sang đồ họa HD WebGL2 mượt mà (bầu trời 5 tầng mây mờ ảo & mây 3D parallax theo giờ/gió thực, mặt trời/trăng lưỡi liềm, sóng biển lấp lánh, chú mèo chibi trắng tối giản tự di chuyển & tương tác, thanh kéo 24h bỏ khung, khung kính mờ trong suốt `Kính mờ/Kính sâu`) và nối **Google OAuth thật** qua cầu `postMessage` trong `cfsync.js` (`1ccm2KL8iaTlf5IhneoJQjvyEoGdmeGy2`).
  - **Giao diện & Bộ Icon SVG Đại Dương Toàn Web (`/dobai-ocean-ui.js`, Drive ID `1t9ICk_P3b4PB4y2cjyQZfhZgSzYgQebx`):** Bảng màu Xanh Hoàng Gia/Cobalt & Sương Biển chuẩn tương phản cao, Hero Đại Dương có sóng & la bàn xoay chậm, bộ icon SVG tự vẽ tay có hoạt cảnh (`MutationObserver` tự nâng cấp không phá vỡ logic gốc) và hiệu ứng gợn sóng ripple.
  - **Deploy & Kiểm chứng:** Triển khai bằng **Wrangler chính chủ** (Version `faab273b-771f-492f-9024-b4d536836e25`, `https://dobai.bh13.workers.dev`), kiểm tra trực quan trên trình duyệt Chromium thật (0 lỗi JS/WebGL). Tổng ngân sách Astra 6.3 đã dùng: `4,030,598 / 10,000,000` token (`40.3%`).

