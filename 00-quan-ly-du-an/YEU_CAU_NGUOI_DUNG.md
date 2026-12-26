# Yêu Cầu & Luật Bắt Buộc Của Chủ Dự Án

Tài liệu này tổng hợp toàn bộ yêu cầu cốt lõi và luật làm việc do chủ dự án (`tung116201013`) đặt ra.

## 1. Luật đồng bộ & lưu trữ (Bắt buộc từ 26/12/2026)
- **Mọi file do agent tạo ra hoặc cập nhật** đều phải được **đẩy lên cả GitHub và Google Drive (tài khoản 5 TB, thư mục `antigravity/`)** để lưu trữ và đồng bộ.
- File nặng không đẩy được lên GitHub (model weights `.gguf`/`.onnx`/`.pt`, ảnh `.zip`, PDF lớn, binary build) phải đẩy lên đúng thư mục con trong `antigravity/` trên Google Drive và cập nhật mục lục tại `00-quan-ly-du-an/MUC_LUC_BO_CUC_FILE.md`.
- Duy trì thường xuyên thư mục riêng **`00-quan-ly-du-an/`** gồm: tiến độ, yêu cầu người dùng, những việc đã làm, mục lục bố cục file và miêu tả dự án.

## 2. Yêu cầu về chất lượng dữ liệu & model Flash
- Dữ liệu huấn luyện phải đạt chất lượng cao nhất: đáp án chuẩn do đội agent kiểm duyệt kỹ, phát hiện lỗi là sửa ngay.
- **Model Flash nâng cấp** không chỉ **nhanh và nhẹ**, mà **độ chính xác và chất lượng nhận dạng tiếng Việt + công thức toán phải cao**.
- Được phép tham khảo kiến trúc và mã nguồn SOTA trên mạng và GitHub (như `Topdu/OpenOCR` SVTRv2, `PaddleOCR` PP-LCNetV3, các dataset OCR tiếng Việt mở) để xây dựng và huấn luyện trực tiếp.

## 3. Quy định về Subagent & Model AI
- Đội agent kiểm duyệt/gõ tay dùng ít nhất 5+ agent (đã dùng 7 agent Gemini Helium).
- Model thấp nhất cho subagent phải từ **Gemini Helium (`flash`)** trở lên.
- **Cấm dùng:** `Gemini Hydrogen` (`flash_lite`) và `Claude Sonnet 5.5`.
- Chỉ dùng **Claude Opus 5.5** hoặc **Gemini Carbon** khi gặp việc khó mà agent chính không tự xử lý được.
- Chỉ dùng các model nằm trong danh sách cho phép của chủ dự án (`Gemini Neon`, `Gemini Carbon`, `Gemini Helium`, `Claude Opus 5.5`).

## 4. Quy định về vận hành & giao tiếp
- Không chạy model OCR dưới nền bằng `nohup` (tránh treo/tắt máy ảo mất tiến độ).
- Khi thấy model dừng hoặc lỗi phải nhanh chóng chẩn đoán, sửa lỗi và chạy lại.
- **Thông báo ngắn gọn**, hạn chế báo cáo lặt vặt phần việc agent để tiết kiệm hạn mức.
- Ngôn ngữ trao đổi: **Tiếng Việt**, súc tích, rõ ràng.
