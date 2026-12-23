# GIAO VIỆC CHO HYDROGEN — OCR v3 "SIÊU OCR" (3 lô)

Bạn (Hydrogen) có môi trường chạy mô phỏng, tự chạy và kiểm mã được như Claude. Bạn là phụ tá của Claude trong dự án **dobai** (web học tiếng Anh một file `index.html` + Cloudflare Worker, chạy trên điện thoại). Claude không viết mã nặng: **bạn viết khối, Claude ghép vào `index.html` thật và chạy thử bằng Playwright 400×800.** OCR v2.1 (4 khối `ocr-pre`, `ocr-eng`, `ocr-post`, `ocr-ui`) đã chạy; lô này **nâng cấp trên nó**, không viết lại từ đầu.

## 0. MỤC TIÊU VÀ ĐIỀU PHẢI HIỂU ĐÚNG
Mục tiêu: một **"siêu OCR"** đọc được trong MỘT lần chạy: **chữ in, chữ viết tay, bảng biểu, công thức, hình ảnh, nhiều ngôn ngữ chữ Latin (ưu tiên tiếng Anh + tiếng Việt)**, ra kết quả hợp nhất (Markdown + LaTeX, bảng, hình).

**Bạn KHÔNG huấn luyện model.** "Siêu model" ở đây là **hệ thống (pipeline) nhiều bộ đọc chuyên biệt** do một **bộ định tuyến** điều phối:
`ảnh/PDF → tiền xử lý → phân tích bố cục (chia vùng) → mỗi vùng giao cho bộ đọc đúng loại → ghép theo thứ tự đọc → hậu xử lý → xuất`.
Mỗi loại nội dung có **bộ đọc cục bộ nếu có model đã kiểm chứng**, và **luôn có đường AI nhìn ảnh làm phương án dự phòng** (có xác nhận trước khi gửi ảnh ra ngoài). Chỗ nào chưa có model cục bộ đáng tin: **dựng khung cắm sẵn (cùng chữ ký), dùng AI cho tới khi có model; KHÔNG bịa tên tệp model, tên đầu vào/ra ONNX, địa chỉ tải**. Ghi thẳng ở mục D.

Nguyên tắc: **không đo thì không gọi là chính xác hơn.** Mọi thay đổi phải có số trước/sau (CER/WER) trên cùng tập mẫu.

## 1. Hiện trạng v2.1 và chỗ yếu
| Tầng | Đang có | Chỗ yếu |
|---|---|---|
| `ocr-pre` | Canvas thuần: xám/tăng nét mực, khử bóng, xóa dòng kẻ, deskew, auto-rotate, trim | Một bộ tham số cho mọi ảnh; chưa có nhị phân thích ứng riêng cho viết tay; chưa thử nhiều biến thể rồi chọn |
| `ocr-eng` Nhanh | Tesseract `vie+eng` | Không có độ tin cậy từng dòng để so với tầng Chuẩn; chỉ 2 ngôn ngữ |
| `ocr-eng` Chuẩn | DB det (ngưỡng 0,3, hộp **thẳng trục**) → VietOCR encoder/decoder ONNX, giải mã **greedy**, chỉ giữ độ tin cậy trung bình | Không beam, không ứng viên thay thế, không độ tin cậy từng ký tự; dòng cong/nghiêng bị cắt sai |
| `ocr-eng` AI viết tay | Gửi ảnh ≤ 1200 px, 2 ảnh/lần, một câu lệnh | Gửi cả trang, không cắt vùng, không kiểm chéo, lộ ảnh dù máy đã đọc đúng phần lớn |
| `ocr-post` | Từ điển âm tiết Việt, sửa 1-edit bảo thủ | Chỉ biết tiếng Việt → dòng lẫn tiếng Anh dễ bị "sửa" sai; không dùng ngữ cảnh, không dùng ứng viên bộ giải mã |
| `ocr-ui` | 3 bước, chọn chế độ, so sánh, "Đo OCR" | Chưa có CER/WER chuẩn; chưa có soát dòng nghi ngờ; chưa biết bảng/công thức/hình |
**Chưa có hẳn:** phân tích bố cục, bảng, công thức, hình, định tuyến theo loại vùng.

## 2. BA LÔ (nộp theo thứ tự ưu tiên; hết chỗ thì ghi `DỞ`, **không nộp mã cắt cụt**)

### LÔ 1 — NỀN CHÍNH XÁC: thước đo + giải mã tốt + hậu xử lý + soát nhanh · vá `ocr-eng`, `ocr-post`, `ocr-ui`; khối mới `ocr-bench`
**1A. Thước đo (làm TRƯỚC, bắt buộc).** `LIBX.ocr2.bench.run({tiers,set})` → `{perTier:{cer,wer,dauErr,ms},perSample[]}`; `bench.cer(a,b)`, `bench.wer(a,b)` là hàm thuần (Levenshtein, chuẩn hóa NFC, gộp khoảng trắng). `dauErr` = tỷ lệ lỗi **chỉ sai dấu** (đúng chữ cái nền). Tập mẫu đọc cặp `{file,text}` như `samples/ground_truth.json`; cho người dùng **thêm mẫu** (ảnh + chữ đáp án) lưu qua `LIBX._.metaSet`. Hiện bảng so sánh các tầng trong thẻ "Đo OCR" của `ocr-ui`. Mở rộng đo cho bảng/công thức ở Lô 2 (xem 3B, 3C).
**1B. Giải mã tốt cho tầng Chuẩn.**
- **Beam search** cho decoder VietOCR, `beam` = 1|3|5 (mặc định 3). **`beam:1` PHẢI cho kết quả giống hệt bản greedy hiện tại** (làm bộ thử hồi quy). Giải phóng tensor từng nhánh.
- Mỗi dòng trả `{text, conf, charConf[], alts[{text,score}]}` (n-best top 3).
- **Đọc lại thích ứng:** dòng có `conf` thấp → đọc lại với 1–2 biến thể (nhị phân Sauvola, tăng tương phản, co/dãn chiều cao ±10 %), chọn kết quả `conf` cao/đồng thuận nhiều nhất. Chỉ cho dòng nghi ngờ. Có `opts.budgetMs` cho điện thoại yếu.
- **Phát hiện dòng:** hộp **xoay được** nắn thẳng trước khi đọc; ngưỡng det thích ứng (0,3 → 0,2/0,4 theo mật độ) + mở rộng hộp; tách dòng dính; giữ `mergeDiacriticBoxes`, `sortColumnAware`.
**1C. Hậu xử lý có ngữ cảnh (`ocr-post`).**
- **Nhận biết ngôn ngữ từng từ:** từ có trong từ điển Anh (nạp lười, nguồn hợp pháp — mục 5) thì **không** ép sang âm tiết Việt; chỉ sửa khi độ tin cậy thấp **và** ứng viên tốt hơn rõ rệt.
- **Ưu tiên ứng viên có trong n-best** của bộ giải mã (đáng tin hơn đoán mù 1-edit); dùng `charConf[]` để chỉ sửa đúng ký tự yếu.
- Bigram cặp từ nhẹ **nếu có bảng**; không có thì bỏ qua, **không bịa** (ghi D).
- **Từ điển cá nhân:** chỗ người dùng đã sửa tay → nhớ qua `LIBX._.metaSet`, ưu tiên lần sau.
- Giữ nguyên tắc **bảo thủ**: sửa nhầm tệ hơn bỏ sót; `autoApply` chỉ khi chắc, còn lại thành "đề xuất".
**1D. Giao diện soát nhanh (`ocr-ui`).** Kết quả theo dòng, dòng `conf` thấp **tô vàng**; chạm dòng → xem **ảnh cắt dòng** + chọn trong n-best hoặc sửa tay; nút "Chỉ soát dòng nghi ngờ"; sửa xong → nhớ từ điển cá nhân; nút "Đưa dòng này cho AI đọc lại"; gợi ý "Thêm vào bộ đo" (ảnh + chữ đã sửa).

### LÔ 2 — BỐ CỤC + BẢNG + CÔNG THỨC + HÌNH (phần "siêu") · khối mới `ocr-layout`, `ocr-table`, `ocr-math` (+ `ocr-route` nối chung)
**2A. Phân tích bố cục `LIBX.ocr2.layout(image)` → `regions[{type,box,order,conf}]`**, `type` ∈ `text | handwriting | table | formula | figure | header | footer`.
- Cách làm cục bộ **không cần model mới**: từ kết quả det + projection + XY-cut + đo mật độ (đường kẻ ngang/dọc dày → `table`; vùng ít chữ nhiều điểm ảnh liên thông lớn, không có dòng chữ → `figure`; dòng ngắn có ký hiệu `∑ √ ∫ ^ _ =`, tỷ lệ cao/rộng lạ, chỉ số trên/dưới → ứng viên `formula`; nét mực không đều/độ nghiêng thay đổi → ứng viên `handwriting`).
- **Phân loại chữ in/viết tay:** dùng chỉ số đơn giản (độ đều nét, độ đều chiều cao ký tự, độ nghiêng) + **so độ tin cậy VietOCR**: dòng conf rất thấp và nét không đều → `handwriting`. Ghi ngưỡng ở D. Không chắc → chuyển sang AI (xem 2E), đừng cố đoán.
- Có `opts.hints` để người dùng ép loại vùng ("vùng này là bảng/công thức/viết tay") — chạm vùng trong UI để đổi loại.
**2B. Bảng `LIBX.ocr2.table(region)` → `{rows,cols,cells[{r,c,rs,cs,text}], md, html, csv}`.**
- Bảng **có đường kẻ:** tìm đường ngang/dọc bằng chiếu + biến đổi hình thái trên canvas → lưới → cắt từng ô → đọc từng ô bằng bộ đọc chữ (Chuẩn) → ghép. Ô gộp (rowspan/colspan) làm ở mức đơn giản; ghi giới hạn ở D.
- Bảng **không kẻ:** gióng cột theo khoảng trắng dọc ổn định giữa các dòng; không chắc → trả về dạng chữ thường + cảnh báo, hoặc giao AI.
- Xuất **Markdown, HTML, CSV** (và `.xlsx` nếu `TL.lib('...')` đã có thư viện phù hợp — nếu không thấy trong tệp thì **không đoán, ghi D**).
- Đo: thêm vào `bench` chỉ số "đúng số hàng/cột" và CER theo ô.
**2C. Công thức `LIBX.ocr2.math(region)` → `{latex, conf, via}`.**
- Giao diện cắm: bộ đọc cục bộ (nếu có model OCR công thức ONNX đáng tin) **và** AI nhìn ảnh với lệnh yêu cầu **LaTeX thuần**, không giải thích. Mặc định dùng AI (có `confirm`). **Không tự bịa model/tệp/tên tensor cục bộ**; nếu viết khung cho model cục bộ thì ghi "chưa thử" ở D.
- **Kiểm LaTeX:** tự kiểm cân ngoặc `{}`, `\left/\right`, `\begin/\end`, lệnh lạ → báo "cần soát"; nếu `window.katex` có sẵn trong tệp khối thì dùng để dựng thử, **không có thì bỏ qua**, đừng tự nạp CDN mà không ghi ở D (sandbox không thử được).
- Đầu ra thêm dạng **Unicode đọc được** cho công thức đơn giản (chỉ số trên/dưới, phân số ngắn, `→`, `⇌`, nhiệt độ…) để dán vào Word/Nạp đề được ngay (app có đề Hóa nên **công thức hóa học** `H₂SO₄`, `Fe³⁺`, `→` là ca đầu tiên cần đúng).
**2D. Hình `LIBX.ocr2.figure(region)` →** cắt ảnh vùng hình (PNG/JPEG, giữ vị trí trong thứ tự đọc), ghi chú tùy chọn "mô tả hình bằng AI" (mặc định Tắt). Hình **không** bị OCR thành rác: nếu trong hình có chữ ngắn (nhãn trục, chú thích) thì đọc riêng và gắn kèm.
**2E. Bộ định tuyến `LIBX.ocr2.run({mode:'super', …})`:** layout → mỗi vùng gọi bộ đọc đúng loại; vùng không chắc loại / conf thấp → **hàng đợi AI** gộp theo lô (xem Lô 3). Trả kết quả hợp nhất:
`{blocks:[{type,order,box,text|md|latex|cells|img,conf}], md, text, notes}`; xuất **Markdown + LaTeX** (công thức bao `$…$`/`$$…$$`), bảng Markdown/HTML, hình dạng `![](data:…)` hoặc tệp riêng. Thứ tự đọc hỗ trợ **2 cột**. Tiến độ nhiều giai đoạn qua `onProg`, hủy bằng `signal`.
**2F. UI:** bản xem **chồng khung vùng lên ảnh** (màu theo loại), chạm vùng để đổi loại/đọc lại riêng vùng đó/bật AI cho vùng đó; tab kết quả theo loại. Chế độ mới "Siêu OCR" trong thẻ chế độ có sẵn.

### LÔ 3 — VIẾT TAY + AI LAI + NHIỀU NGÔN NGỮ LATIN + XUẤT RA · khối mới `ocr-hybrid`, `ocr-lang`, `ocr-export`
**3A. Chữ viết tay: lai máy + AI.** `LIBX.ocr2.run({tier:'hybrid'})`: máy (Chuẩn) đọc cả trang → dòng `conf` thấp/nhiều từ lạ/`handwriting` mới **cắt dòng** gửi AI → trộn lại đúng vị trí. Lệnh AI tốt hơn: nêu **ngữ cảnh** (Việt/Anh/lẫn, môn học), giữ dấu, ghi `[?]` chỗ không chắc, **mỗi dòng một dòng kết quả** (khớp lại ô dễ), kèm "máy đọc là …, hãy kiểm lại" làm gợi ý. Giữ độ phân giải gốc của dòng (không ép 1200 px cả trang). **Bỏ phiếu hai lần** (tùy chọn, mặc định Tắt vì tốn lượt): chỉ nhận chữ khớp, chỗ lệch → "cần soát". Luôn **xác nhận trước khi gửi ảnh ra ngoài và nói rõ bao nhiêu dòng/vùng sẽ gửi** (đã có `confirm`).
**3B. Tầng cắm `hw-local` (khung, chưa có model):** cùng chữ ký `{text,conf}` như các tầng khác để sau này cắm model viết tay cục bộ (H2: VietOCR handwritten → ONNX). Không tự bịa tệp model; ghi "chưa thử" ở D.
**3C. Nhiều ngôn ngữ chữ Latin.** `LIBX.ocr2.lang`: danh sách ngôn ngữ hỗ trợ (ưu tiên **Việt, Anh**; thêm Pháp, Tây Ban Nha, Đức, Ý, Bồ Đào Nha, Indonesia… nếu dùng được qua Tesseract `lang` hoặc AI). Phát hiện ngôn ngữ từng dòng/vùng nhẹ (bộ ký tự đặc trưng + từ điển Anh/Việt; không đủ chắc → hỏi/đánh dấu). Dòng **không phải Việt/Anh** → đường Tesseract nhiều ngôn ngữ hoặc AI, **không** bị bộ hậu xử lý Việt "sửa". Dữ liệu ngôn ngữ nạp lười, có tiến độ và hủy; ghi tên/kích thước dữ liệu chưa kiểm chứng ở D.
**3D. Xuất (`ocr-export`).** Từ `blocks` ra: `.txt`, `.md` (có LaTeX), `.docx` (bảng thật, công thức dạng Unicode hoặc ảnh, hình chèn đúng chỗ — dùng `TL.lib('jszip')` như A4/`HUONG_DAN` đã làm; **nếu không thấy API `TL` trong tệp được đính, ghi "không thấy" ở D và làm bản tối thiểu**), `.csv` cho từng bảng. Nối với **Nạp đề**: văn bản + công thức Unicode vào `UIMPC.parseExam`, bảng thành đoạn dễ đọc (xem `nap-de-patch.txt` đang dùng `ocr2.run` + `ocr2.fix`; **giữ tương thích**).
**3E. Chấm điểm lô cuối:** `bench` chạy chế độ `super`/`hybrid` trên mẫu viết tay (hw_0, hw_1) và mẫu trang có bảng/công thức; in CER/WER, % vùng phân loại đúng, % công thức LaTeX hợp lệ, số lượt/ảnh gửi AI.

## 3. RÀNG BUỘC BẮT BUỘC (đã gây lỗi thật ở các lô trước)
- Mỗi khối là **IIFE**; tự khai `const $ = id => document.getElementById(id)` (`$` toàn cục của app là `querySelector`); **không thêm tên toàn cục** — mọi thứ treo dưới `window.LIBX.ocr2` (mới: `.bench .layout .table .math .figure .lang .hybrid .export`). Cấm: `TL, PDFX, IMGX, TS, V, S, D, W`.
- **Không `stopPropagation()`** (logic click app ở `document`); ủy quyền bằng `closest('[data-o3-…]')`; **không** dùng `data-uimp, data-tl-*, data-afc, data-af, data-pm-*, data-at-*, data-oc-*, data-ws-*, data-lb-*, data-ae-*, data-rx-*`. Tiền tố CSS **`o3-`** (đã có `o2-`, `o2e-`).
- `e.code` của `DOMException` là SỐ → nhận lỗi `TL.mkErr` bằng `typeof e.code === 'string'`. Mã lỗi chỉ: `unsupported, encrypted, corrupt, invalid, empty, too-large-for-device, network`. `RangeError`/hết bộ nhớ → `too-large-for-device`.
- `== null` thay `a || b` với `''`/`0`. Không `preventDefault` trên `touchmove`.
- **Không `localStorage`/`sessionStorage`** (dùng `LIBX._.metaGet/metaSet`).
- Canvas ≤ 12 triệu điểm ảnh; giải phóng canvas/tensor ngay; hủy bằng `signal` (`checkAbort`); nhường giao diện (`yieldTick`); chạy tốt trên **điện thoại**.
- Nền sáng, nút ≥ 40 px, tiếng Việt, đúng ở 400 px, tôn trọng `prefers-reduced-motion`.
- **Tương thích ngược:** `LIBX.ocr2.run/fix/pre` giữ chữ ký; tham số mới đều tùy chọn; mặc định hành vi như v2.1. `beam:1` = bản cũ.
- Thư viện ngoài (nếu cần): chỉ qua `TL.lib` khi có trong tệp; nạp CDN thì **ghim phiên bản**, ghi ở D; sandbox của Claude **không** ra được CDN/HF nên Claude không thử thật được.
- **Bạn có môi trường chạy mô phỏng (giống Claude): HÃY CHẠY THẬT mã và bộ THỬ của bạn trước khi nộp** (trong trình duyệt/JS của bạn, dựng DOM/canvas giả hoặc dùng canvas thật nếu có), sửa tới khi đạt, rồi **dán kết quả chạy thật** (số đo, ca nào đạt/trượt) kèm bài nộp. Không chỉ "đọc mã thấy đúng". Mỗi THỬ là hàm `async () => {…}` trả `{ten, dat, loi[], so}`, **không mạng** (giả lập `fetch`; model ONNX giả/rất nhỏ nếu cần), dọn mọi thứ trong `finally`. Nếu môi trường của bạn tải được CDN/model thật thì **thử thật và ghi rõ** đã thử gì, kết quả gì (Claude không có mạng nên rất cần số này); không tải được thì ghi ở D. Hồi quy bắt buộc: `beam:1` = cũ; `cer/wer` đúng ca biết trước; layout phân đúng ảnh tổng hợp (tự vẽ canvas: đoạn chữ, bảng kẻ, công thức, hình); bảng ra đúng số hàng/cột; LaTeX kiểm ngoặc đúng.
- Viết gọn, comment ngắn; tổng mã mới/vá ≲ 150 KB.

## 4. ĐÍNH KÈM (Claude gửi cùng)
Các tệp đính kèm **phẳng, từng tệp riêng** (không có zip/thư mục): `spec.md` (tệp này) · `dobai-ocr2-v2.1-4khoi.html` (**nguồn sự thật** của 4 khối `ocr-pre`, `ocr-eng`, `ocr-post`, `ocr-ui`) · `TAI_LIEU_PHU.txt` (đáp án mẫu + thông số tiền xử lý hw_0 + bản vá Nạp đề) · `am_tiet_vi.txt` (từ điển âm tiết Việt) · `ocr2-tests.js` (mẫu phong cách bộ THỬ, bản v2) · ảnh mẫu: `hw_0.jpg`, `hw_1.jpg` (viết tay, có đáp án), `vietocr_sample.png`, `vietocr_page.jpg` (chữ in), `hw_0_tien_xu_ly.png`, `hw_0_vung_dong.png` (kết quả tiền xử lý và tách dòng của hw_0). Nếu có tệp nào bạn không mở được, nói ngay ở đầu bài nộp.
**Không có** `index.html` (7,9 MB) và **không có** khối `ocr-easy` (màn "📷 Đọc chữ") — nó nằm trong `index.html`; Claude tự gắn chế độ mới vào đó. Chỉ dùng tên toàn cục có trong các tệp trên (`LIBX`, `TL`, `toast`). Cần tên/API khác → ghi ở **mục D**, không đoán. Hàm AI nhìn ảnh/`confirm` được truyền vào qua `opts` (`askVision`, `confirm`) như v2.1, không tự gọi mạng.

## 5. VIỆC HYDROGEN KHÔNG LÀM ĐƯỢC (người dùng/Claude lo)
| Việc | Ai | Ghi chú |
|---|---|---|
| Bộ mẫu đáp án: ~20 ảnh chữ in (sạch/chụp xiên/tối), ~20 ảnh viết tay thật, ~10 trang có **bảng**, ~10 trang có **công thức** (Toán/Lý/Hóa), mỗi ảnh có đáp án | Người dùng | Để máy đọc trước, **chỉ sửa chỗ sai** → lưu thành đáp án |
| Đo CER/WER với model thật | Người dùng trên điện thoại (hoặc Claude nếu có tệp model, qua `npm`) | Sandbox chặn HF/jsdelivr |
| Từ điển tiếng Anh + bảng cặp từ | Người dùng chọn nguồn | **Kiểm giấy phép** (`am_tiet_vi.txt` là GPL-2.0, chưa quyết nhúng) |
| Model công thức/viết tay cục bộ | Sau | Cần chọn + xuất ONNX; chưa kiểm chứng |
| Khóa AI nằm trong `index.html` | Người dùng quyết | Nên chuyển Secret ở Worker |

## 6. ĐẦU RA (đúng thứ tự)
1. Mỗi lô một phần, trước mỗi phần: `PHẦN n — <khối> — ĐỦ` hoặc `DỞ`. **Ưu tiên khi bị cắt:** 1A → 1B → 1C → 2A → 2B → 2C → 1D → 2E → 2F → 3A → 3C → 3D → 2D → 3B → 3E.
2. Khối **vá**: patch SEARCH/REPLACE (mỗi SEARCH xuất hiện **đúng 1 lần**) *hoặc* nguyên khối thay thế — chọn **một** cách cho mỗi khối và nói rõ.
3. **Bộ THỬ** từng lô (code block riêng) theo mục 3.
4. **Bảng tự rà:** IIFE/`$`/không tên toàn cục mới/không `stopPropagation`/không `localStorage`; `typeof e.code === 'string'`; `== null`; tiền tố `o3-`; 400 px & nút ≥ 40 px; giải phóng canvas/tensor; hủy bằng `signal`; tương thích ngược; **chữ ký từng hàm `LIBX.ocr2.*` đã làm**; mỗi kỳ vọng THỬ đã đối chiếu mã.
5. **Mục D — chỗ chưa chắc/không kiểm chứng được:** ngưỡng đã chọn (beam, conf, det, phân loại vùng) và lý do; thời gian ước tính trên điện thoại; mọi dữ liệu/thư viện/CDN dùng + giấy phép; phần nào chỉ là **khung chưa có model**; chỗ chưa thử vì không có mạng/model/`index.html`.
Làm xong thì **DỪNG**, không đề xuất lô kế tiếp.

## 7. Claude làm gì sau khi nhận
1. Python chèn/vá khối vào `index.html` (`assert count==1`), sau 4 khối OCR v2.1, trước `<script src="/cfsync.js">`; gắn chế độ "Siêu OCR" vào `ocr-easy`.
2. Playwright 400×800: nghe `pageerror`, chạy **nguyên văn** THỬ, kiểm `LIBX.ocr2` đủ hàm, hồi quy v2.1, không tràn ngang.
3. Đối chiếu kết quả chạy thật của bạn với kết quả Playwright của Claude; gom lỗi theo khối gửi lại bạn sửa **một lượt**. Phần cần mạng/model/AI thật → người dùng thử trên điện thoại, đọc số CER/WER ở thẻ "Đo OCR".
