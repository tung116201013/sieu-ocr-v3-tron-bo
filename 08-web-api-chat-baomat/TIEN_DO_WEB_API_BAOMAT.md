# Tiến Độ Phiên Web API, AI Chat & Bảo Mật (`08-web-api-chat-baomat/`)

> **Quy tắc phân vùng (chống ghi đè phiên OCR đang chạy song song):**
> - Phiên này **CHỈ** tạo/sửa mã nguồn, backend/worker, tài liệu trong thư mục `08-web-api-chat-baomat/`.
> - **KHÔNG chạm** vào `04-du-lieu/`, `05-models/`, `06-colab-training/`, `07-nghien-cuu-khoa-hoc/`, `00-quan-ly-du-an/TIEN_DO_VA_DA_LAM.md`.
> - Trước khi đẩy Git (`sync_all.py`), luôn chạy `git pull --rebase origin main`.
> - **Với file `index.html` trên Google Drive (`1PiNX-IcRa47cvJ8-ICDmvZsrzvaRM6_Y` — CẤM commit lên GitHub):**
>   1. Luôn tải bản mới nhất từ Drive ngay trước khi sửa (`gdrive readonly download 1PiNX-IcRa47cvJ8-ICDmvZsrzvaRM6_Y -o /tmp/index_latest.html`).
>   2. **KHÔNG sửa** 2 khối `<script id="ocr-eng">` và `<script id="ocr-post">` (thuộc phiên OCR).
>   3. Chỉ vá phần API / AI Chat / Bảo mật, kiểm tra `node --check`, rồi cập nhật lại bằng `gdrive mutate update 1PiNX-IcRa47cvJ8-ICDmvZsrzvaRM6_Y`.

## Trạng thái
- Đã khởi tạo phân vùng độc lập cho phiên Web API / AI Chat / Bảo mật (01/01/2027).
