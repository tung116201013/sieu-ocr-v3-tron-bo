# Phân tích Chuyên sâu Batch 3 (Papers #25 – #36): Giảm lỗi Dấu thanh & Dấu phụ Tiếng Việt cho Flash OCR v7.0 & ViToneFix v2

**Hệ thống mục tiêu:**
- **Visual Model (Flash OCR v6.0):** `FlashRepSVTRv6` (`RepSVTREncoder` + `ZoneAwareHeightPool` 3-strip + 2-layer SVTR + `LocalDiacriticConv` DWConv 1x7 + CTC head), `9.08 MB` INT8 ONNX, input `H=48`, stride `W/4`, `T=W/4`, train bằng SGM + Aux Tone-Head + Tone-Weighted CTC.
- **Post-OCR Model (ViToneFix-Tiny):** `1.03 MB` INT8 ONNX, 3-layer Conv-Transformer, OOD-locked với `am_tiet_vi.txt`.
- **Ràng buộc cứng:** Chạy browser WASM nhanh & gọn (tổng `<= 15 MB` INT8 ONNX), train trên `1x Colab T4 GPU` trong `~20–30 phút`.

---

## 1. Bảng tổng hợp toàn bộ 12 bài báo (Batch 3: #25 – #36)

| STT | arXiv ID | Năm | Tên bài báo | Kỹ thuật lõi | Mức độ áp dụng cho Flash OCR |
|---:|:---:|:---:|---|---|---|
| 25 | `2408.02253` | 2024 | Advancing Post-OCR Correction: A Comparative Study of Synthetic Data | So sánh 4 phương pháp sinh dữ liệu Post-OCR; đề xuất **Glyph Similarity** dùng feature detector CV (ORB/AKAZE/SIFT) tính ma trận nhầm lẫn ký tự + tỷ lệ lỗi thực 5:1:1 | **CAO** (Dữ liệu & Confusion Matrix cho ViToneFix v2) |
| 26 | `2308.15262` | 2023 | Enhancing OCR Performance through Post-OCR Models: Adopting Glyph Embedding for Improved Correction | Kết hợp embedding ngữ nghĩa (CharBERT) với **Visual Glyph Embedding** (vector đặc trưng hình thái ký tự từ CNN, train open-set có garbage class) qua 2 encoder song song | **CAO** (Static Glyph Embedding lookup `<64 KB` cho ViToneFix v2) |
| 27 | `2612.03484` | 2026 | Nuqta OCR: Open Vision-Language Models for Arabic Document OCR with Faithful Diacritics (Tashkeel) | **Counterfactual Twins** (cùng câu render với dấu khác nhau / không dấu), **Mark/Dot Survival Check** dưới nhiễu, **Label Audit & Clean Annealing**, 2 lớp full-attention init-0 | **CAO** (Data/Augmentation/Training recipe 0 MB overhead cho Flash v7.0) |
| 28 | `2509.05335` | 2025 | A Stroke-Level Large-Scale Database of Chinese Character Handwriting and the OpenHandWrite_Toolbox | CSDL tâm lý-ngôn ngữ học nét viết tay chữ Hán (42 người × 1.200 chữ trên tablet) và toolbox `OpenHandWrite_Toolbox` (PsychoPy) | **THẤP** (Nghiên cứu hành vi viết tay online tiếng Trung, không dùng cho OCR ảnh) |
| 29 | `2403.13330` | 2024 | Efficient scene text image super-resolution with semantic guidance (SGENet) | STISR siêu nhẹ (0.73M params) dùng `SVTR-T` làm semantic extractor + Bidirectional Cross-Attention + Channel Attention Fusion (`f3 + f2 * CA(f1)`) | **TRUNG BÌNH** (Nhẹ nhưng vẫn tốn thêm bước SR trên WASM; học được khối Fusion `CA` và Position-Aware L1) |
| 30 | `2210.06924` | 2022 | Scene Text Image Super-Resolution via Content Perceptual Loss and Criss-Cross Transformer Blocks (TATSR) | **Criss-Cross Transformer Block (CCTB)** tách Attention dọc (hình thái ký tự) & ngang (chuỗi); **Content Perceptual (CP) Loss** trên multi-scale feature map của STR | **CAO** (Axial Vertical-Horizontal Attention & Feature Consistency Loss cho Flash v7.0) |
| 31 | `2311.09759` | 2023 | Scene Text Image Super-resolution based on Text-conditional Diffusion Models (TCDM) | Dùng 3 Text-conditional Diffusion Models (Synthesizer, Super-resolver, Degrader) và UNet + text prior bottleneck cho STISR | **THẤP** (Diffusion quá nặng cho cả WASM lẫn giới hạn train 20–30 phút T4) |
| 32 | `2311.13317` | 2023 | Recognition-Guided Diffusion Model for Scene Text Image Super-Resolution (RGDiffSR) | Latent Diffusion (135M–200M params, 200 DDIM steps) nhận diện dẫn đường ở các tầng nông encoder/decoder + `L1` trên logits `R(x_LR) - R(x_HR)` | **THẤP** (Quá nặng; chỉ rút ra nhận xét: guidance hiệu quả nhất ở tầng nông & L1 distillation LR-HR) |
| 33 | `2204.14044` | 2022 | C3-STISR: Scene Text Image Super-resolution with Triple Clues | Kết hợp 3 manh mối: Recognition (`L1+KL` LR-HR), Visual (Skeleton Painter + DCN), Linguistical (**Bidirectional Cloze LM** fine-tune bằng `L1+KL` theo HR recognizer) | **TRUNG BÌNH – CAO** (LR-HR logit distillation & soft-probability interface cho ViToneFix v2) |
| 34 | `2410.02309` | 2025 | Decoupling Layout from Glyph in Online Chinese Handwriting Generation | Sinh quỹ đạo bút viết tay chữ Hán online bằng LSTM Layout Generator + 1D U-Net Diffusion Synthesizer | **THẤP** (Sinh dữ liệu nét bút viết tay online, không giải quyết bài toán nhận dạng dấu) |
| 35 | `2206.03001` | 2022 | PP-OCRv3: More Attempts for the Improvement of Ultra Lightweight OCR System | **SVTR-LCNet** (đưa Global Mix ra sau pooling), **GTC** (Attention dẫn đường CTC khi train, bỏ khi inference), **U-DML**, **TextConAug**, **RSEConv**, **TextRotNet/UIM** | **CAO** (Tương thích 100% kiến trúc `FlashRepSVTR`, áp dụng trực tiếp vào Flash v7.0) |
| 36 | `2611.21054` | 2026 | Dataset Distillation for Handwritten Text Recognition: An Empirical Study | Thử nghiệm Dataset Distillation (GM, DM, MTT) cho CRNN-CTC với text medoids; kết quả âm (không vượt random real lines). Có mẹo init `blank_bias = -5.0` | **THẤP** (DD thất bại trên CTC; chỉ tham khảo mẹo khởi tạo blank bias `-5.0` chống sụp đổ CTC sớm) |

---

## 2. Phân tích chi tiết TOP 6 bài báo đột phá nhất cho Flash v7.0 & ViToneFix v2

### 1) Paper #35 (`2206.03001`) — PP-OCRv3: Guided Training of CTC by Attention (GTC) + U-DML + TextConAug + RSEConv
**Mức độ áp dụng: CAO (Ưu tiên số 1 cho Flash OCR v7.0 — 0 MB overhead khi inference)**

- **Công thức / Cơ chế cốt lõi:**
  1. **GTC (Guided Training of CTC by Attention):** Trong khi train, gắn thêm một nhánh **Attention Sequence Decoder** nhẹ (1-layer Transformer Decoder hoặc GRU-Attention) song song với CTC Head trên cùng backbone feature `F` (sau `ZoneAwareHeightPool` + 2-layer SVTR). Khi inference trên ONNX/WASM, **cắt bỏ hoàn toàn nhánh Attention**, chỉ giữ lại CTC Head!
  2. **U-DML (Unified Deep Mutual Learning):** Cho nhánh CTC (`P_ctc`) và nhánh Attention (`P_att`), đồng thời áp dụng loss kết hợp + mutual distillation trên feature trung gian (`F_cnn`, `F_svtr`) và phân phối xác suất:
     $$\mathcal{L}_{total} = \mathcal{L}_{CTC\_weighted} + \lambda_{att}\mathcal{L}_{CE\_Att} + \lambda_{dml}\text{KL}(P_{ctc} \parallel P_{att}) + \lambda_{feat}\|F_{backbone} - F_{att\_ctx}\|_2^2$$
     *(Lưu ý: Do `T=W/4` của CTC khác độ dài token `L` của Attention, thực hiện align hoặc dùng Teacher-Student CTC-to-CTC nếu cần logit-level KL, hoặc dùng feature pooling / GTC feature fusion trực tiếp vào backbone như PP-OCRv3).*
  3. **TextConAug:** Ghép nối (concatenate) theo chiều ngang 2 ảnh dòng chữ ngẫu nhiên trong cùng mini-batch (`img = concat([img_1, img_2], dim=W)`, `label = label_1 + " " + label_2`) để tăng độ dài ngữ cảnh và đa dạng tổ hợp ký tự ngay trong lúc train.
  4. **RSEConv (Residual Squeeze-and-Excitation):** Thay SE thuần bằng `out = x + SE(Conv(x))` để tránh SE triệt tiêu các kênh feature quan trọng trên mạng siêu nhẹ (channel nhỏ). Ngoài ra đặt `weight_decay = 1e-5` cho CTC Head và `3e-5` cho backbone.

- **Tại sao giảm lỗi dấu tiếng Việt?**
  - Điểm yếu chí tử của **CTC** là giả định *độc lập có điều kiện giữa các frame* (conditional independence): frame `t` chứa nguyên âm `a` và frame `t` hoặc `t+1` chứa dấu sắc/huyền ít được mô hình hóa ràng buộc phụ thuộc dài hạn với cả âm tiết (`nghiêng`, `thủy`, `khuyên`). Nhánh **Attention Decoder** lại học cực tốt sự phụ thuộc chuỗi & ngữ cảnh ký tự. Khi dùng GTC + U-DML ép backbone `RepSVTR` phải phục vụ tốt cả Attention Decoder lẫn CTC Head, các biểu diễn đặc trưng trước CTC Head buộc phải mã hóa rõ ràng ranh giới âm tiết và dấu thanh/phụ đi kèm — mà **không tốn thêm 1 byte nào trong file ONNX**.
  - `TextConAug` tạo ra các cụm từ ghép bất ngờ (giảm overfit vào N-gram quen thuộc của tập train).

- **Cách implement cho Flash v7.0 (PyTorch/ONNX):**
  ```python
  # Trong train_flash_v7.py (chỉ bật khi self.training):
  class FlashRepSVTRv7(nn.Module):
      def __init__(..., use_gtc_att=True):
          ...
          if use_gtc_att:
              # Chỉ dùng lúc train, không export sang ONNX!
              self.gtc_decoder = LightweightAttentionDecoder(d_model=..., vocab_size=...)
  # Khi export ONNX: chỉ trace encoder -> pool -> svtr -> diacritic_conv -> ctc_head
  # Kích thước ONNX tăng: 0.00 MB! Thời gian train T4: chỉ tăng ~10-12%.
  ```

---

### 2) Paper #27 (`2612.03484`) — Nuqta OCR: Counterfactual Twins + Mark Survival Check + Clean Annealing
**Mức độ áp dụng: CAO (Đột phá về Data & Loss cho dấu tiếng Việt — 0 MB overhead)**

- **Công thức / Cơ chế cốt lõi:**
  1. **Counterfactual Twins (Cặp song sinh phản thực):** Render *cùng một chuỗi chữ* nhưng cố tình thay đổi dấu thanh/dấu phụ (thành cặp tối thiểu hợp lệ hoặc sai chính tả có chủ đích như `ma / má / mà / mả / mã / mạ`, `bán / bàn / bản / bạn`, `dư / dữ / dự`, `tân / tẩn / tấn`) hoặc render bản bị lược dấu. Nhờ đó, **Language Prior bên trong SVTR/Transformer không thể đoán mò dựa vào xác suất từ vựng**, buộc visual encoder phải nhìn thật sự vào từng chấm/nét dấu!
  2. **Dot/Mark Survival Check (Kiểm tra sống sót của dấu dưới nhiễu):** Khi áp dụng blur, giảm độ phân giải, JPEG compression lên ảnh tổng hợp, render song song 2 ảnh với cùng random seed degradation: ảnh gốc có dấu $I_{mark}$ và ảnh bỏ dấu $I_{bare}$ (ví dụ `á` vs `a`, `ạ` vs `a`, `ă` vs `a`). Tính tỷ lệ ink của dấu còn sống sót sau nhiễu:
     $$r_{survive} = \frac{\| \tilde{I}_{mark} - \tilde{I}_{bare} \|_1 / \| I_{mark} - I_{bare} \|_1}{\| \tilde{I}_{bare} \|_1 / \| I_{bare} \|_1 + \epsilon}$$
     Nếu $r_{survive} < 0.35$ (dấu đã bị mờ/mất do augmentation quá tay), **từ chối mẫu nhiễu đó hoặc giảm mức độ degradation** (Nuqta ghi nhận lọc ~6.3% dòng bị mất dấu bởi nhiễu), tránh gán nhãn "có dấu" cho một ảnh mà dấu đã bị xóa sạch!
  3. **Label Audit & Clean Annealing:** Ở 10–15% epoch cuối, giảm Learning Rate về 0 (cosine/linear decay to 0) chỉ trên tập dữ liệu sạch nhất đã được kiểm định nhãn khớp 100% với pixel ảnh (real print + clean synthetic).

- **Tại sao giảm lỗi dấu tiếng Việt?**
  - Tiếng Việt bị bệnh y hệt tiếng Ả Rập trong bài báo: khi ảnh hơi mờ hoặc dấu thanh (`hỏi` vs `ngã`, `sắc` vs `huyền`, `nặng` dưới chân) bị suy giảm, mô hình bị **Language Prior chi phối** — tự động đoán từ phổ biến nhất (`công ty`, `học sinh`, `quyết định`) thay vì đọc đúng dấu thực tế trên ảnh (nhất là với tên riêng, từ hiếm, hoặc lỗi đánh máy trên văn bản thật).
  - Ngược lại, khi augment blur/downscale quá mạnh làm dấu nặng (`.`) hoặc dấu hỏi/ngã biến mất khỏi pixel mà nhãn vẫn giữ nguyên, mô hình học thói quen **ảo giác dấu** (hallucinate diacritics). `Mark Survival Check` triệt tiêu triệt để nhãn bẩn do augmentation!

- **Cách implement cho Flash v7.0 (PyTorch Data Pipeline):**
  - Trong bộ sinh dữ liệu tổng hợp / online augmentation:
    1. Tạo batch **Counterfactual Twins**: với 15–20% câu trong epoch, sinh cặp `(img_a, text_a)` và `(img_b, text_b)` cùng font/background/noise nhưng `text_b` đổi 1–2 dấu thanh hoặc `ă↔â↔a`, `ô↔ơ↔o`, `ư↔u`, `đ↔d`.
    2. Trong hàm `apply_degradation(img, text)`: định kỳ kiểm tra hoặc cài đặt ngưỡng `Mark Survival Check` khi blur/resize xuống `H=48` (đặc biệt với font nhỏ `< 16px`), đảm bảo `diff_after / diff_before >= 0.35` ở vùng top/bottom (`y < 0.3H` và `y > 0.75H`).
    3. Thêm phase **Clean Annealing** (3–5 phút cuối trên Colab T4): LR decay về `0` trên tập clean audited (`~100%` exact match).

---

### 3) Paper #30 (`2210.06924`) — TATSR: Criss-Cross Axial Attention & Multi-Scale Content Perceptual (CP) Loss
**Mức độ áp dụng: CAO (Nâng cấp trực tiếp Encoder & Loss của Flash v7.0)**

- **Công thức / Cơ chế cốt lõi:**
  1. **Criss-Cross Transformer Block (CCTB):** Thay vì attention dày đặc 2D tốn $O((HW)^2)$ hay sụp đổ chiều cao sớm bằng pooling tĩnh, CCTB tách thành 2 Transformer trực giao: **Vertical Transformer** (tương tác giữa các pixel theo cột dọc $H$) để học cấu trúc hình thái ký tự/dấu theo chiều thẳng đứng, và **Horizontal Transformer** (theo hàng $W$) để học chuỗi ngữ cảnh.
  2. **Content Perceptual (CP) Loss:** Thay vì chỉ ép loss ở xác suất đầu ra (dễ xung đột tối ưu), tính khoảng cách L2 chuẩn hóa trên **đa tầng feature map $\phi_j$** ($j=1..5$) của mạng STR:
     $$\mathcal{L}_{CP}(\phi, I_{LR}, I_{HR}) = \sum_{j=1}^{M} \lambda_j \frac{1}{C_j H_j W_j} \|\phi_j(I_{LR}) - \phi_j(I_{HR})\|_2^2$$
     Tầng nông ($\phi_1, \phi_2$) bảo toàn **nét mảnh và hình dáng dấu**; tầng sâu bảo toàn **ngữ nghĩa chuỗi**.

- **Tại sao giảm lỗi dấu tiếng Việt?**
  - Trong Flash v6.0, `ZoneAwareHeightPool` chia chiều cao thành 3 dải tĩnh (`top / mid / bot`). Nếu chữ bị nghiêng, méo phối cảnh nhẹ, hoặc font có chữ hoa cao / dấu kép (`ấ`, `ậ`, `ử`, `ợ`), vị trí dấu bị dịch chuyển dọc giữa dải `top` và `mid`. Nếu trước `ZoneAwareHeightPool` (khi feature map còn kích thước `H' = 6` hoặc `12`, `W' = W/4`), ta đặt **1 khối Vertical Axial Self-Attention siêu nhẹ** (chiều dài chuỗi chỉ `L = H' = 6` hoặc `12` — cực kỳ rẻ về FLOPs!), mỗi cột thời gian `t` sẽ tự động liên kết động vùng dấu mũ/thanh trên cao với thân nguyên âm ở giữa và dấu nặng ở dưới bất kể font size hay độ nghiêng!
  - Đồng thời, khi train Flash v7.0 với **Clean-vs-Degraded Consistency (CP Loss)** trên 2–3 tầng nông của `RepSVTREncoder`, mạng học được bất biến nét dấu trước blur/JPEG/shadow!

- **Cách implement cho Flash v7.0 (PyTorch/ONNX):**
  ```python
  class VerticalAxialBlock(nn.Module):
      """Đặt trước ZoneAwareHeightPool khi feature shape là [B, C, H', W'] (H'=6 hoặc 12)"""
      def __init__(self, dim, num_heads=4):
          super().__init__()
          self.norm = nn.LayerNorm(dim)
          self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
      def forward(self, x):
          B, C, H, W = x.shape
          # Reshape thành (B*W, H, C) -> attention chỉ trên H=6 hoặc 12 phần tử!
          xt = x.permute(0, 3, 2, 1).reshape(B * W, H, C)
          xt = xt + self.attn(self.norm(xt), self.norm(xt), self.norm(xt), need_weights=False)[0]
          return xt.reshape(B, W, H, C).permute(0, 3, 2, 1)
  ```
  - Chi phí ONNX: `~0.15–0.25 MB` INT8; tốc độ trên WASM cực nhanh vì `H'=6..12` rất nhỏ (`H'^2 = 36..144` phép nhân).
  - Trong training loop: cho cặp `(img_clean, img_degraded)` qua `RepSVTREncoder` (img_clean chạy `no_grad` hoặc EMA teacher), cộng `0.1 * sum_j MSE(phi_j(degraded), phi_j(clean).detach())`.

---

### 4) Paper #25 (`2408.02253`) — Advancing Post-OCR Correction: Glyph Similarity Synthetic Data
**Mức độ áp dụng: CAO (Tạo bộ dữ liệu nhiễu dấu sát thực tế nhất cho ViToneFix v2)**

- **Công thức / Cơ chế cốt lõi:**
  - Phân tích trên ICDAR2017/2019 cho thấy **87.9% lỗi OCR thuộc dạng thay thế 1:1** (1 ký tự nhận nhầm thành 1 ký tự khác), và tỷ lệ tổng quát Thay thế : Xóa : Chèn là **5 : 1 : 1**.
  - **Thuật toán Glyph Similarity (Method 4):** Với mỗi cặp ký tự $(i, j)$ trong bộ chữ cái, render ảnh trên tập font $F$ (bao gồm font in, scan, nghiêng, mảnh) và dùng feature detector CV $q \in \{\text{ORB}, \text{AKAZE}, \text{SIFT}\}$ (hoặc pixel/SSIM ở vùng dấu) để tính độ tương đồng chuẩn hóa:
    $$S(i, j, q) = \frac{1}{|F|} \sum_{f \in F} \frac{J(i, j, f, q)}{D(i, j, f, q)}$$
    trong đó $J$ là Jaccard Index của các điểm đặc trưng trùng khớp và $D$ là khoảng cách trung bình giữa các cặp điểm khớp. Chuẩn hóa theo hàng để lấy phân phối xác suất thay thế có điều kiện $P(j \mid i)$.
  - Kết hợp với **Method 2/3 (Image Creation + Real-World Alignment)**: sinh ảnh từ text sạch -> làm mờ/nhiễu -> chạy qua chính OCR engine (Flash v6.0) -> căn chỉnh RETAS để rút ra ma trận xác suất nhầm lẫn thực tế của hệ thống!

- **Tại sao giảm lỗi dấu tiếng Việt?**
  - Nếu train ViToneFix-Tiny bằng nhiễu ngẫu nhiên đồng đều, mô hình lãng phí dung lượng cho các lỗi phi lý (như `á` nhầm thành `k`), trong khi ngoài thực tế Flash OCR chỉ nhầm các cặp cực kỳ giống nhau về hình học: `á ↔ à ↔ ả ↔ ã`, `ă ↔ â ↔ a`, `ộ ↔ ố ↔ ồ`, `ư ↔ u`, `ỉ ↔ ì ↔ i`, `đ ↔ d`.
  - Việc xây **Vietnamese Glyph Similarity Matrix** (đặc biệt tính ở độ phân giải thực tế `H=48` sau khi blur nhẹ) + **Flash v6 Confusion Matrix** giúp tạo ra hàng triệu câu lỗi dấu tiếng Việt *giống hệt lỗi thật* cho ViToneFix v2 trong vài phút mà không cần gán nhãn tay!

- **Cách implement cho ViToneFix v2:**
  - Viết script offline (< 2 phút trên CPU) dựng ma trận `P_conf[char_i, char_j]` cho toàn bộ ~190 ký tự tiếng Việt bằng tổ hợp:
    - `0.5 * Empirical_Flash_v6_Confusion` (chạy Flash v6 trên 50k dòng synthetic degraded rồi align Levenshtein),
    - `0.5 * MultiFont_Visual_Similarity` (render từng ký tự ở `H=48` với 20 font tiếng Việt phổ biến, blur nhẹ $\sigma=0.8$, tính Cosine/SSIM trên crop chuẩn hóa thay cho SIFT/ORB vốn ít keypoint trên glyph nhỏ).
  - Áp dụng tỷ lệ `5:1:1` (sub:del:ins) theo `P_conf` khi sinh dữ liệu train ViToneFix v2.

---

### 5) Paper #26 (`2308.15262`) — Glyph Embedding cho Post-OCR Correction
**Mức độ áp dụng: CAO (Cải tiến kiến trúc ViToneFix v2 với chi phí `< 64 KB`)**

- **Công thức / Cơ chế cốt lõi:**
  - Post-OCR thông thường chỉ nhận đầu vào là token ID (ngữ nghĩa thuần túy), nên rất kém ở **từ đơn hoặc cụm ngắn ít ngữ cảnh** (nhầm lẫn giữa các từ hợp lệ về mặt ngôn ngữ nhưng khác dấu, ví dụ `"bán"` vs `"bàn"`).
  - Bài báo kết hợp **CharBERT embedding** với **Visual Glyph Embedding** (vector đặc trưng hình ảnh trung bình của từng ký tự trích xuất từ CNN phân loại ký tự open-set có thêm lớp *garbage* để không bị overfit).
  - Kết quả thực nghiệm trên ICDAR2023 cho thấy thêm Glyph Embedding giúp giảm mạnh lỗi: PaddleOCR CER giảm từ `0.1771 -> 0.0283`, TrOCR CER giảm từ `0.0478 -> 0.0013`, và sửa được cả **từ đơn**.

- **Tại sao giảm lỗi dấu tiếng Việt?**
  - Trong `ViToneFix-Tiny` (`1.03 MB` INT8 ONNX), khi mô hình gặp 2 ứng viên cùng tồn tại trong `am_tiet_vi.txt` (ví dụ `"lỗi"` vs `"lõi"`, `"mất"` vs `"mắt"`, `"hỏa"` vs `"hòa"`), nếu chỉ có embedding ký tự rời rạc, Transformer không biết `ổ` giống `ỗ` hơn là giống `ộ` hay `ơ` về mặt thị giác!
  - Khi thêm **Visual Glyph Embedding cố định** (tính sẵn từ ảnh ký tự hoặc trích từ lớp chiếu của Flash v6 CTC head!) vào đầu vào của ViToneFix v2, Transformer biết chính xác mức độ "gần nhau về mặt nét/dấu" giữa `ả` và `ã`, `ă` và `â`, giúp suy luận sửa lỗi theo cả **ngữ cảnh + khả năng nhầm thị giác**.

- **Cách implement cho ViToneFix v2 (PyTorch/ONNX):**
  - Không dùng ResNet50 (quá nặng). Thay vào đó, tính **bảng tra tĩnh `glyph_emb`** kích thước `[vocab_size, 32]` (với `vocab_size ≈ 256`, chỉ tốn `256 * 32 * 1 byte ≈ 8 KB` INT8!) bằng cách:
    - Render mỗi ký tự qua 10 font tiếng Việt + SVD/PCA hoặc lấy trực tiếp **weight vector của CTC linear head** của Flash OCR v6 (đã học sẵn không gian tương đồng thị giác giữa các ký tự có dấu!).
  - Trong `ViToneFixV2`:
    ```python
    x = self.char_emb(token_ids) + self.glyph_proj(self.glyph_table[token_ids])
    ```
  - Chi phí ONNX: **< 20 KB**, 0 latency đáng kể!

---

### 6) Paper #33 (`2204.14044`) — C3-STISR: Bidirectional Cloze LM + LR-HR Probability Distillation
**Mức độ áp dụng: TRUNG BÌNH – CAO (Nâng cấp giao tiếp Flash OCR ↔ ViToneFix v2 & CTC Distillation)**

- **Công thức / Cơ chế cốt lõi:**
  1. **Recognizer LR-HR Distillation Loss:** Ép phân phối đầu ra của bộ nhận dạng trên ảnh mờ/thấp ($I_{LR}$) khớp với phân phối trên ảnh nét ($I_{HR}$):
     $$\mathcal{L}_{rec} = k_1 \| R(I_{LR}) - R(I_{HR}) \|_1 + k_2 \text{KL}\big(R(I_{LR}) \,\|\, R(I_{HR})\big)$$
  2. **Language Model fine-tuned với Visual Confusion (Linguistical Clue):** Một **Bidirectional Cloze character-level LM** được pretrain bằng đột biến chính tả (spelling mutation & recovery), sau đó fine-tune bằng chính $\mathcal{L}_{ling} = k_1 \| p_{LM} - R(I_{HR}) \|_1 + k_2 \text{KL}(p_{LM} \,\|\, R(I_{HR}))$ khi nhận **phân phối xác suất (probability distribution)** từ recognizer thay vì chuỗi hard-text.

- **Tại sao giảm lỗi dấu tiếng Việt?**
  - Hiện tại Flash OCR xuất ra chuỗi hard-text cho ViToneFix-Tiny sửa, làm **mất toàn bộ thông tin độ tự tin (confidence / top-2 candidates)** tại từng âm tiết! Ví dụ: nếu Flash OCR phân vân `52% "hỏi"` vs `46% "hói"` tại một chữ bị nhòe, bản hard-text chỉ đưa `"hỏi"` sang ViToneFix — ép ViToneFix phải "đoán mù" liệu chữ đó có bị nhầm hay không.
  - Nếu Flash OCR truyền **Top-2 ký tự kèm xác suất (hoặc entropy độ bất định theo ký tự)** vào ViToneFix v2, ViToneFix biết chính xác *vị trí nào thị giác đang lưỡng lự giữa dấu sắc và dấu hỏi* để dùng ngữ cảnh chốt phương án đúng mà không sửa nhầm các chữ có confidence cao!
  - Đồng thời, dùng $\mathcal{L}_{rec}$ (`L1 + KL` trên CTC logits/probs giữa ảnh clean và ảnh degraded trong batch) giúp Flash v7.0 giữ phân phối dấu sắc nét ngay cả khi ảnh bị nén/mờ.

- **Cách implement cho Flash v7.0 + ViToneFix v2:**
  - Trên Flash v7.0: Khi train cặp `(clean, degraded)`, thêm `loss_distill = 0.5 * L1(p_deg, p_clean.detach()) + 0.5 * KL(p_deg || p_clean.detach())` ở các non-blank frames.
  - Trên ViToneFix v2: Thay vì chỉ nhúng 1 token `c_1` tại vị trí `i`, nhận thêm `(c_1, p_1, c_2, p_2)` từ CTC frame peak của Flash OCR:
    $$e_i = p_1 \cdot E(c_1) + p_2 \cdot E(c_2) + E_{conf}(\text{quantize}(p_1 - p_2))$$
    Chỉ thêm 1 phép tính trọng số tổng cực nhỏ trong PyTorch/ONNX (~0.02 MB), vẫn hoàn toàn OOD-locked qua `am_tiet_vi.txt`!

---

## 3. Ghi chú ngắn các bài còn lại (#29, #31, #32, #36, #28, #34)
- **#29 (`2403.13330`, SGENet — TRUNG BÌNH):** Dù nhỏ nhất họ STISR (`0.73M` params), việc chạy thêm 1 mô hình SR trước OCR trên WASM vẫn làm tăng độ trễ đáng kể và có nguy cơ "vẽ nhầm" dấu phụ nếu SR bị ảo giác. Đáng học nhất từ SGENet là công thức **Channel-Attention Fusion (`f3 + f2 * CA(f1)`)** nếu ta cần trộn feature từ `LocalDiacriticConv` với feature ngữ cảnh `SVTR`.
- **#32 (`2311.13317`, RGDiffSR — THẤP):** Quá nặng (148M–200M params, 200 bước DDIM), nhưng thí nghiệm ablation ở Bảng 2 chứng minh một quy luật rất khớp với Flash OCR: **tín hiệu dẫn đường nhận dạng tương tác hiệu quả nhất ở các tầng nông độ phân giải cao** (bỏ tầng sâu chỉ giảm 0.1% acc mà nhẹ hơn 25% params).
- **#36 (`2611.21054`, DD for HTR — THẤP):** Báo cáo kết quả âm (Dataset Distillation không hiệu quả cho chuỗi CTC). Mẹo nhỏ hữu ích ở Sec 3.2: khởi tạo **output bias của CTC blank token = `-5.0`** để tránh hiện tượng CTC sụp đổ về toàn blank ở những epoch đầu (rất hữu ích nếu train Flash v7.0 từ đầu trong 20–30 phút T4).
- **#28 (`2509.05335`), #31 (`2311.09759`), #34 (`2410.02309`):** Quá xa bài toán OCR dấu tiếng Việt trên web/WASM (hoặc quá nặng với Diffusion, hoặc thuộc mảng sinh nét viết tay online tiếng Trung) -> đánh giá **THẤP**.

---

## 4. Lộ trình tích hợp đề xuất (Đảm bảo `<= 15 MB` INT8 ONNX & `20–30 phút` T4)

| Hạng mục nâng cấp | Nguồn bài báo | Tác động dung lượng INT8 ONNX | Thời gian train thêm (1x T4) |
|---|---|---:|---|
| **GTC (Attention Decoder phụ lúc train) + TextConAug + RSEConv** | #35 (PP-OCRv3) | `+0.00 MB` (bỏ Attention khi export) | `+10–15%` (~3 phút) |
| **Counterfactual Vietnamese Twins + Mark Survival Check + Clean Annealing** | #27 (Nuqta OCR) | `+0.00 MB` (data & training recipe) | `+0%` (lọc/tạo data offline) |
| **Vertical Axial Attention (trước ZoneAwareHeightPool) + Multi-scale CP Consistency Loss** | #30 (TATSR) | `+0.20 MB` (`H'=6..12`) | `+8%` (~2 phút) |
| **Glyph-Similarity Synthetic Data (5:1:1) cho ViToneFix v2** | #25 (Guan & Greene) | `+0.00 MB` (data recipe) | `+0%` |
| **Static Visual Glyph Embedding + Top-2 Soft Probability Input cho ViToneFix v2** | #26 + #33 (C3-STISR) | `+0.03 MB` (`~30 KB` bảng tra) | `+5%` (<1 phút) |
| **Tổng cộng Flash v7.0 + ViToneFix v2** | — | **`~10.34 MB` (Rất xa trần `15 MB`!)** | **Hoàn toàn vừa khung `20–30 phút` T4** |
