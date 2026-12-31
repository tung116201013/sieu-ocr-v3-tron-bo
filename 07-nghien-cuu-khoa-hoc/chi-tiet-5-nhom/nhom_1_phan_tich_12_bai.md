# Báo cáo phân tích Batch 1 (Papers #01 – #12): Giảm lỗi dấu tiếng Việt cho Flash OCR v7.0 & ViToneFix v2

**Bối cảnh hệ thống mục tiêu:**
- **Visual OCR (`Flash OCR v6.0` / `FlashRepSVTRv6`)**: `RepSVTREncoder` + `ZoneAwareHeightPool` (3-strip) + 2-layer SVTR + `LocalDiacriticConv` (`DWConv 1x7`) + CTC head; dung lượng **9.08 MB INT8 ONNX**, input $H = 48$, stride $W/4$ ($T = W/4$); train bằng **SGM + Aux Tone-Head + Tone-Weighted CTC**.
- **Post-OCR (`ViToneFix-Tiny`)**: 3-layer Conv-Transformer, **1.03 MB INT8 ONNX**, khóa từ vựng OOD bằng `am_tiet_vi.txt`.
- **Ràng buộc cứng**: Tổng dung lượng **$\le 15$ MB INT8 ONNX** chạy mượt trên **WebAssembly (WASM)** phía trình duyệt; thời gian huấn luyện **~20–30 phút trên 1× Colab T4 GPU**.

---

## 1. Bảng tổng hợp toàn bộ 12 bài báo (Batch 1)

| STT | arXiv ID | Năm | Tên bài báo | Kỹ thuật lõi | Mức độ áp dụng cho Flash OCR |
|---:|---|---:|---|---|---|
| 01 | `2410.13305` | 2024 (AAAI'25) | *Reference-Based Post-OCR Processing with LLM for Precise Diacritic Text in Historical Document Recognition* | Tạo pseudo-GT page2page từ ebook (HTML) bằng Levenshtein sliding-window + GPT-4o-mini + thuật toán cắt chống hallucination; bộ **VieBookRead** (25,585 trang). | **TRUNG BÌNH** |
| 02 | `2211.05407` | 2022 (RIVF'22) | *UIT-HWDB: Using Transferring Method to Construct A Novel Benchmark for Evaluating Unconstrained Handwriting Image Recognition in Vietnamese* | Phương pháp **Transferring**: chuyển nét online (`VNOnDB`) sang ảnh offline với phân phối màu chữ/nền khớp ảnh thật (`IAM`) qua **Beta($\alpha, \beta$)**; bộ **UIT-HWDB** (110k từ, 7.2k dòng). | **CAO** |
| 03 | `2609.24903` | 2026 | *ToneCL: Contrastive Learning for Few-Shot Syllable-Level Tone Classification* | Contrastive pretraining (InfoNCE/SimCLR) trên MFCC giọng nói (~1s) với augmentation bảo toàn thanh điệu (*frequency band rejection*, $p=0.4$). | **THẤP** *(Miền audio/speech, không phải ảnh/text)* |
| 04 | `2506.05061` | 2025 | *A Survey on Vietnamese Document Analysis and Recognition: Challenges and Future Directions* | Khảo sát tổng quan DAR tiếng Việt (Tesseract, VOHTR BLSTM/AED, MC-OCR, MLLM, công cụ synthetic). | **THẤP** *(Bài tổng quan, không có module/loss mới cụ thể)* |
| 05 | `1709.07104` | 2017 | *On the Use of Machine Translation-Based Approaches for Vietnamese Diacritic Restoration* | Dịch không dấu $\to$ có dấu bằng PBMT (Moses 97.32%) vs NMT Seq2Seq (96.15%, nhanh gấp 2×); phân tách **Type-1** (mũ/móc/đ) và **Type-2** (5 dấu thanh). | **TRUNG BÌNH** |
| 06 | `2610.20461` | 2026 | *Equal CER, Unequal Damage: Severity-Weighted Character Error Rate for OCR* | Metric **semCER** trên **Extended Grapheme Clusters (NFC)**; trọng số mức độ nghiêm trọng từ LLM judge & student 0.8B; phát hiện lỗi **chỉ sai dấu** ở tiếng Việt nặng **0.48** và **87–93% real-word errors** ở VLM. | **CAO** |
| 07 | `1912.06900` | 2019 (EMNLP'19) | *Efficient Convolutional Neural Networks for Diacritic Restoration* | **Acausal TCN (A-TCN)**: 1D dilated conv nhìn đối xứng quá khứ & tương lai ($x_{t-d}\dots x_{t+d}$, $k=5$, dilation $1,2,4\dots$ + LayerNorm), đạt **2.5% DER / 7.7% WER** tiếng Việt, nhanh hơn BiLSTM **270%–334%**. | **CAO** |
| 08 | `2408.12480` | 2024 | *Vintern-1B: An Efficient Multimodal Large Language Model for Vietnamese* | MLLM 1B (InternViT-300M + Pixel Shuffle + MLP + Qwen2-0.5B) fine-tune trên 3M+ QA tiếng Việt (Viet-OCR-VQA, Viet-Receipt-VQA...). | **THẤP** *(1B params quá nặng cho WASM 15 MB; chỉ dùng được tập dữ liệu mở)* |
| 09 | `2509.09131` | 2025 | *ViRanker: A BGE-M3 & Blockwise Parallel Transformer Cross-Encoder for Vietnamese Reranking* | Cross-encoder reranker RAG tiếng Việt (BGE-M3 + RoPE + BPT + hybrid hard-negative BM25/MMR). | **THẤP** *(Bài toán IR/RAG reranking, encoder quá nặng)* |
| 10 | `2510.04003` | 2025 | *Enhancing OCR for Sino-Vietnamese Language Processing via Fine-tuned PaddleOCRv5* | Fine-tune PP-OCRv5 với cơ chế **GTC-NRTR (Teacher Attention)** chưng cất sang **SVTR-HGNet (Student CTC)** qua $L = \lambda_1 L_{\text{CTC}} + \lambda_2 L_{\text{KD}}$; suy luận chỉ giữ nhánh CTC siêu nhẹ (+12.5% exact acc). | **CAO** |
| 11 | `2604.27712` | 2026 | *Linguistically Informed Multimodal Fusion for Vietnamese Scene-Text Image Captioning: Dataset, Graph Framework, and Phonological Attention* | Phân tích **52.8% diacritic collision** & **14.8% divergence ở OCR conf $\ge 0.8$**; kiến trúc **PhonoSTFG** với **Vietnamese Phonological Attention Bias 8 chiều** (chỉ **1,656 params**) + Gated Dual-Stream + Learnable Scalar Residual $\sigma(\alpha)$. | **CAO** *(Đột phá số 1 cho ViToneFix v2)* |
| 12 | `2609.06091` | 2026 | *VIETPROFS: Building and Maintaining a Public Directory of the Vietnamese Research Diaspora* | Web tĩnh + LLM pipeline duy trì danh bạ 5,512 nhà khoa học Việt kiều có tên tiếng Việt chuẩn dấu. | **THẤP** *(Hệ thống web/danh bạ, không liên quan trực tiếp OCR)* |

---

## 2. Phân tích chuyên sâu Top 7 ý tưởng có tính ứng dụng cao nhất

### Ý tưởng #1 (Paper #11 — `2604.27712` PhonoSTFG): Pairwise Vietnamese Phonological Attention Bias + Learnable Residual cho ViToneFix v2
- **Phát hiện thực nghiệm cốt lõi về lỗi dấu tiếng Việt:**
  - Phân tích trên *ViTextCaps* (15,729 ảnh scene-text) cho thấy **52.8%** từ vựng đích (và **38.1%** từ vựng OCR) bị **diacritic collision** — tức khi bỏ dấu sẽ trùng với ít nhất 1 từ khác (nhóm nguy hiểm nhất: `do` 23 từ, `dung` 20 từ, `co` 19 từ, `dong` 17 từ, `ban` 13 từ).
  - Đo lường thực tế độ lệch dấu giữa OCR và con người (*Caption–OCR Diacritic Divergence*): trung bình **20.6%** cặp từ khớp gốc bị sai dấu; ở OCR confidence thấp ($<0.5$) tỷ lệ lệch lên tới **40.8%**, nhưng ngay cả ở **confidence cao ($\ge 0.8$)** vẫn còn tới **14.8%** sai dấu (ví dụ *nguyên* $\leftrightarrow$ *nguyễn* ở conf 0.81, *quan* $\leftrightarrow$ *quán* $\leftrightarrow$ *quản* ở conf $>0.76$).
- **Kiến trúc & Công thức đề xuất từ bài báo:**
  - Mỗi âm tiết tiếng Việt tuân theo cấu trúc cứng $C_1 w V C_2 T$ (26 âm đầu, 2 âm đệm, 23 âm chính, 12 âm cuối, 6 thanh điệu). Qua chuẩn hóa **Unicode NFD** + kiểm tra 35+ luật âm vị học (`IsVietnamese`), mỗi cặp token $(i, j)$ được trích xuất vector nhị phân **8 chiều** $p_{ij} \in \{0,1\}^8$:
    - Nhóm A (Cấu trúc âm tiết): $p_1 = \mathbb{I}[C_1(i)=C_1(j)]$, $p_2 = \mathbb{I}[V(i)=V(j)]$, $p_3 = \mathbb{I}[C_2(i)=C_2(j)]$, $p_4 = \mathbb{I}[\text{rhyme}(i)=\text{rhyme}(j)]$ với $\text{rhyme} = (w, V, C_2)$.
    - Nhóm B (Thanh điệu): $p_5 = \mathbb{I}[\text{tone}(i)=\text{tone}(j)]$, $p_6 = \mathbb{I}[\text{toneclass}(i)=\text{toneclass}(j)]$ (nhóm *bằng*: ngang/huyền vs *trắc*: sắc/hỏi/ngã/nặng).
    - Nhóm C (Dấu & Hợp lệ): $p_7 = \mathbb{I}[\text{base\_strip\_tone}(i)=\text{base\_strip\_tone}(j)]$, $p_8 = \mathbb{I}[\text{VN}(i) \land \text{VN}(j)]$.
  - Cộng **Phonological Attention Bias** song song vào điểm attention của từng head $h$:
    $$A^{(h)}_{ij} = \frac{q_i^{(h)\top} k_j^{(h)}}{\sqrt{d_h}} + {w_{\text{ph}}^{(h)}}^\top \text{ReLU}(W_{\text{ph}} p_{ij})$$
    với $W_{\text{ph}} \in \mathbb{R}^{32 \times 8}$, $w_{\text{ph}}^{(h)} \in \mathbb{R}^{32}$. Toàn bộ MLP cho 3 layers chỉ tốn **$1,656$ tham số** ($552$ params/layer)!
  - Kết hợp **Learnable Scalar Residual Preservation**: $t^{\text{final}}_i = \text{TransformerLayers}(t_i) + \sigma(\alpha) t_i$ ($\alpha_0 = 0.5$) để tránh hiện tượng *over-smoothing* làm mờ tín hiệu âm tiết gốc qua 3 tầng attention.
- **Tại sao giảm lỗi dấu & Cách triển khai vào `ViToneFix v2` (PyTorch/ONNX):**
  - *Lý do:* Attention chuẩn không biết hai âm tiết trong câu (hoặc giữa token đang xét và các âm tiết lân cận trong từ ghép/láy như *bán*–*bàn*, *xanh*–*xành*, *trường*–*trương*) có cùng vần (`p4`), cùng thanh bằng/trắc (`p6` — cực nhạy với từ láy tiếng Việt!), hay cùng `base` (`p7`).
  - *Triển khai cho ViToneFix v2:*
    1. Trên JS/WASM trước khi gọi `ViToneFix v2` (hoặc ngay trong token pre-processor vốn đã tra `am_tiet_vi.txt`), tính ma trận $P \in \{0,1\}^{L \times L \times 8}$ ($L \le 64$ âm tiết/dòng mất $<0.1$ ms CPU).
    2. Truyền `phono_pair` shape `[1, L, L, 8]` (hoặc `int8`/`float32`) như một input phụ vào ONNX của `ViToneFix v2` (3-layer Conv-Transformer). Trong PyTorch, thêm `PhonoBiasMLP(8 -> 32 -> n_heads)` vào `attn_scores` trước `softmax`.
    3. **Gated Input Confidence (lưu ý từ Ablation Bảng 14 của bài báo):** Bài báo chứng minh thực nghiệm rằng nhân trọng số confidence trực tiếp lên attention key làm giảm CIDEr ($-0.016$), nhưng dùng **Gated Dual-Stream** $g_i = \sigma(W_g [v_{\text{ocr}}; v_{\text{ctx}}] + b_g)$ giữa embedding ký tự OCR và embedding âm tiết giúp mô hình tự cân bằng khi confidence thấp (nhóm $40.8\%$ sai dấu).
    4. Chi phí dung lượng: **+0.002 MB INT8 ONNX**, tốc độ train T4 hầu như không đổi.

---

### Ý tưởng #2 (Paper #10 — `2510.04003` Fine-tuned PaddleOCRv5): Chưng cất GTC-NRTR Teacher $\to$ SVTR CTC Student (0 byte tăng thêm khi deploy)
- **Kỹ thuật & Công thức cốt lõi:**
  - PP-OCRv5 Recognition dùng kiến trúc **hai nhánh khi train, một nhánh khi suy luận**:
    - **Teacher branch (`GTC-NRTR`)**: Decoder dạng Transformer/Attention (Guided Training of CTC) nhận chuỗi đặc trưng từ `RepSVTREncoder` + `ZoneAwareHeightPool`, dự đoán autoregressive có ngữ cảnh hai chiều mạnh.
    - **Student branch (`FlashRepSVTRv6` CTC head)**: Nhánh CTC siêu nhẹ hiện tại của Flash OCR.
  - Hàm loss huấn luyện đồng thời:
    $$\mathcal{L}_{\text{total}} = \lambda_1 \mathcal{L}_{\text{CTC}}^{\text{weighted}} + \lambda_2 \mathcal{L}_{\text{KD}}(\text{logits}_{\text{CTC}}, \text{sg}(\text{logits}_{\text{GTC}})) + \lambda_3 \mathcal{L}_{\text{CE}}^{\text{GTC}}$$
    Trong bài báo #10, cách fine-tune + chưng cất này giúp nâng Exact Accuracy từ **37.5% $\to$ 50.0%** và tăng Average Confidence từ **81.3% $\to$ 91.1%** trên ảnh chữ cổ bị mờ/nhiễu nặng.
- **Tại sao giảm lỗi dấu cho Flash OCR v7.0 & Cách triển khai:**
  - *Lý do:* Đầu CTC mặc định giả định độc lập có điều kiện giữa các timestep $t \in [1, T=W/4]$, nên khi dấu thanh (như sắc/huyền hoặc chấm nặng) bị mờ/lẹm ở 1–2 pixel, CTC rất dễ bỏ dấu hoặc đoán nhầm vì thiếu ngữ cảnh chuỗi dài. Nhánh `GTC-NRTR` (hoặc một 2-layer Transformer Decoder nhỏ gắn chung trên `RepSVTREncoder` features) học được phụ thuộc chuỗi-ngữ cảnh rất tốt và **dẫn hướng lại biểu diễn của `RepSVTREncoder`** cũng như ép phân phối xác suất CTC sắc nét hơn tại các frame chứa dấu.
  - *Triển khai cho Flash v7.0 trên 1× T4 (20–30 phút):*
    1. Flash v6.0 đã có sẵn **SGM (Semantic Guidance Module)** lúc train; nâng cấp SGM thành nhánh **GTC-Transformer Decoder** (2 layers, $d=192$, 4 heads) dùng **cùng bộ từ điển ký tự** với CTC head.
    2. Tính `KLDivLoss(log_softmax(ctc_pooled / T), softmax(gtc_logits.detach() / T))` (hoặc align CTC-attention qua soft-DTW / cross-entropy tại bước align Viterbi bắt buộc — *Forced-Alignment KD* để khớp chiều dài $T=W/4$ với chiều dài nhãn $N$).
    3. **Khi export ONNX INT8:** Gỡ bỏ hoàn toàn nhánh GTC-NRTR. File ONNX vẫn giữ nguyên **9.08 MB**, tốc độ WASM không đổi $1$ ms nào, nhưng encoder đã học được đặc trưng phân biệt dấu sắc/huyền/hỏi/ngã sắc nét hơn hẳn!

---

### Ý tưởng #3 (Paper #07 — `1912.06900` A-TCN): Thay/Nâng cấp nhánh Conv trong ViToneFix v2 bằng Acausal Dilated TCN
- **Kỹ thuật & Công thức cốt lõi:**
  - Thay vì BiLSTM (tuần tự, chậm trên CPU/WASM) hay chỉ Self-Attention thuần (tốn $O(L^2)$, yếu inductive bias cục bộ ở kích thước nhỏ), **Acausal TCN (A-TCN)** sử dụng **1D Dilated Acausal Convolution** nhìn đối xứng cả trái và phải: tại tầng $l$ với dilation $d = 2^{l-1}$ và kernel size $k=5$, phần tử $x_t$ kết hợp thông tin từ $x_{t - 2d}$ đến $x_{t + 2d}$ qua zero-padding đối xứng, dùng **LayerNorm** thay cho WeightNorm và kết nối **Residual**.
  - Kết hợp kỹ thuật **context window + `<w>` boundary token**: chèn token biên từ `<w>` giữa các âm tiết với cửa sổ ngữ cảnh $\pm 10$ từ (21 từ).
  - Kết quả thực nghiệm trên tiếng Việt (chỉ dùng 3.7% tập dữ liệu ~800k từ): A-TCN đạt **2.5% DER** (Diacritic Error Rate) và **7.7% WER**, nhỉnh hơn BiLSTM (2.6% DER / 7.8% WER) trong khi **tốc độ inference nhanh hơn 270%–334%**.
- **Tại sao phù hợp với `ViToneFix v2` & Cách triển khai:**
  - *Lý do:* `ViToneFix-Tiny` hiện tại là *3-layer Conv-Transformer* (1.03 MB INT8). Nếu phần Conv chỉ dùng kernel nhỏ $k=3, d=1$, receptive field cục bộ bị hẹp (chỉ 1–2 âm tiết lân cận). Thay lớp Conv thông thường bằng **A-TCN Residual Block** ($k=5$, dilation $d=1, 2, 4$ qua 3 tầng, receptive field $= 1 + 2 \times \sum (k-1)d / 2 = 29$ vị trí ký tự/âm tiết ngay tức thì với độ phức tạp $O(L)$) sẽ bắt trọn cụm từ ghép 2–4 âm tiết và ngữ cảnh câu dài trên WASM CPU.
  - *Triển khai PyTorch/ONNX:*
    - Dùng `nn.Conv1d(..., kernel_size=5, padding=2*d, dilation=d, groups=...)` (hoặc `DepthwiseSeparable` để giữ size $\le 1.3$ MB INT8) + `LayerNorm` + `GELU` + Residual.
    - ONNX Runtime WASM thực thi `Conv1d` tĩnh có dilation rất nhanh và quantize INT8 ổn định hơn RNN/LSTM nhiều lần.

---

### Ý tưởng #4 (Paper #06 — `2610.20461` semCER): Chuẩn hóa đánh giá Grapheme-Cluster NFC & Chống "Bẫy từ hợp lệ sai ngữ cảnh" (Real-Word Error Trap)
- **Phát hiện thực nghiệm cốt lõi:**
  1. **Extended Grapheme Clusters (UAX #29, NFC):** Các thư viện tính CER phổ biến thường đếm theo Unicode code-point, khiến chữ tiếng Việt dạng NFD hoặc tổ hợp dấu bị tách thành 2–3 đơn vị, làm sai lệch CER và trọng số loss. Phải ép toàn bộ pipeline về **NFC + Grapheme Cluster** (mỗi chữ cái + dấu = 1 đơn vị).
  2. **Trọng số thiệt hại của lỗi dấu tiếng Việt (`Grapheme Load` = 0.48):** Khi đo lường trên 16 ngôn ngữ, lỗi *mark-only* (đúng chữ cái gốc, sai dấu thanh/mũ) ở tiếng Anh chỉ có severity **0.09**, Tây Ban Nha **0.06**, Pháp **0.17**, nhưng ở **tiếng Việt lên tới 0.48** (gần bằng một lỗi thay sai hẳn chữ cái **0.70**!).
  3. **Bẫy Real-Word Error (87%–93%):** Hệ thống có language prior mạnh (như VLM/LM) khi đoán sai ký tự thường tạo ra **một từ tiếng Việt có thật khác** (ví dụ *của đấng thiêng* $\to$ *của đáng thiêng*, *Con Tấm* $\to$ *Con Tám*) với tỷ lệ **87%** trên ảnh in và **93%** trên ảnh viết tay (so với chỉ 25% ở OCR cổ điển). Hậu quả: **cơ chế OOD-lock `am_tiet_vi.txt` của `ViToneFix` hoàn toàn bị vô hiệu hóa trước lỗi real-word** nếu ViToneFix sửa quá tay khi confidence hình ảnh không rõ!
- **Cách triển khai vào `Flash v7.0` & `ViToneFix v2`:**
  1. **Trong `ViToneFix v2` (Confidence-Calibrated Conservative Decoding):** Không chỉ khóa OOD bằng `am_tiet_vi.txt`, phải kết hợp **Visual Margin Gate** từ Flash OCR v7.0: tính hiệu xác suất Top-1 vs Top-2 của CTC tại âm tiết đó ($\Delta p = p_1 - p_2$). Chỉ cho phép `ViToneFix v2` thay đổi dấu khi: (a) từ đầu ra không thuộc `am_tiet_vi.txt`, HOẶC (b) $\Delta p < \tau_{\text{visual}}$ (ảnh thực sự mờ/nhập nhằng dấu) VÀ score ngữ cảnh của ứng viên mới vượt ngưỡng an toàn $\delta_{\text{lm}}$ (tránh tự ý đổi tên riêng *Tấm* $\to$ *Tám* khi ảnh đã nét).
  2. **Trong hàm Loss `Tone-Weighted CTC` của Flash v7.0:** Thay vì gán trọng số đồng đều cho mọi lỗi sai, dựa theo Bảng 11 của bài báo (#06), giữ trọng số phạt **mark-only substitution** cao ($\ge 0.7 \times$ content substitution) trong **Confusion-Aware Focal / Label-Smoothed CTC** giữa các cặp cùng base (ví dụ ma trận chi phí phạt nặng cặp dễ nhầm `a/á/à/ả/ã/ạ`, `ă/â`, `ơ/ô`).
  3. **Trong bộ Eval nội bộ:** Chuyển script đo CER sang **NFC Grapheme-Cluster CER** + thêm chỉ số **Diacritic-Only Error Rate (DER)** và **Real-Word Diacritic Error Rate** (kiểm tra lỗi làm đổi nghĩa thành từ hợp lệ khác, đặc biệt trên tên riêng viết hoa).

---

### Ý tưởng #5 (Paper #02 — `2211.05407` UIT-HWDB): Beta-Distribution Color Transferring & Khắc phục nhầm lẫn Dấu–Dấu / Dấu–Ký tự
- **Kỹ thuật & Phát hiện cốt lõi:**
  - Bộ **UIT-HWDB** (110,745 từ + 7,273 dòng chữ viết tay tiếng Việt) chứng minh rằng khi tổng hợp dữ liệu (từ nét vẽ hoặc font), biến thiên độ dày nét (*stroke-width*) ít quan trọng hơn hẳn **phân phối màu sắc thực tế của nét chữ và nền**.
  - Thuật toán **Transferring** lấy mẫu màu chữ và màu nền từ ảnh tài liệu thật (ví dụ IAM, hóa đơn thật, scan cũ), xấp xỉ mỗi miền bằng phân phối **$\text{Beta}(\alpha_m, \beta_m)$** trong $[0, 1]$ rồi nhân $255.0$ để gán cho pixel nét và pixel nền.
  - Bài báo chỉ ra 3 nhóm lỗi dấu đặc trưng của chữ tiếng Việt thực tế:
    1. **Dấu hỏi vs dấu móc (`ủ` $\leftrightarrow$ `ư`)**
    2. **Dấu sắc vs dấu huyền (`á` $\leftrightarrow$ `à`)** khi nét viết nghiêng/mờ
    3. **Dấu nặng dưới `i` vs dấu chấm than (`ị` $\leftrightarrow$ `!`)**
    4. Thiếu hụt nghiêm trọng ký tự số trong tập báo chí/văn bản (~0.6%–6%), gây lỗi số đi kèm chữ.
- **Cách triển khai vào Data Pipeline của `Flash v7.0`:**
  1. Bổ sung ngay tập **UIT-HWDB-line / word** (công khai trên GitHub) vào hỗn hợp dữ liệu train cho Flash v7.0 (đặc biệt hiệu quả khi kết hợp với ảnh in mờ/scan).
  2. Thay thế color jitter tuyến tính đơn giản trong synthetic generator bằng **Beta-Distribution Ink & Paper Color Transferring**: trích xuất sẵn ~50–100 cặp $(\alpha, \beta)$ từ ảnh scan hóa đơn/sách thực tế Việt Nam (giấy ố vàng, mực xanh nhạt, giấy nhiệt mờ) để mẫu màu chân thực, ép `LocalDiacriticConv (DWConv 1x7)` học được dấu có độ tương phản thấp.
  3. Tạo **Targeted Hard-Negative Synthetic Batch** (khoảng 10–15% batch) tập trung vào các chữ số + các cặp dễ nhầm `ủ/ư`, `á/à`, `ị/!`, `ă/â` với hiệu ứng nghiêng (shear) và mờ cục bộ vùng dấu (top/bottom strip blur).

---

### Ý tưởng #6 (Paper #01 — `2410.13305` VieBookRead): Reference-Based Pseudo-Labeling & Thuật toán cắt Anti-Hallucination cho Teacher Data
- **Kỹ thuật & Công thức cốt lõi:**
  - Khai thác nguồn sách cổ tiếng Việt đã được cộng đồng số hóa dưới dạng ebook (`.epub`/`.html`) nhưng **không có ánh xạ từng trang** với bản PDF scan (**VieBookRead**: 25,585 trang từ 123 sách, giai đoạn 1850–2003, chứa nhiều phương ngữ và chính tả cũ).
  - Pipeline 2 bước không cần gán nhãn tay:
    1. **Localize Reference Window:** Chạy OCR cơ sở lấy đoạn văn bản nhiễu $\to$ dùng **Levenshtein fuzzy matching** trên các cửa sổ trượt văn bản của ebook để định vị chính xác đoạn tham chiếu cục bộ (giảm độ dài context, chống LLM bịa).
    2. **LLM Correction + Anti-Hallucination Trimming:** Prompt LLM chỉ sửa lỗi chính tả/dấu dựa trên reference; sau đó chạy **thuật toán cắt đầu/đuôi**: tách đáp án LLM và text OCR gốc thành list từ, trượt cửa sổ có độ dài $N_{\text{orig}} \pm 1$ trên đáp án LLM và chọn cửa sổ có Levenshtein similarity cao nhất để cắt bỏ phần LLM tự bịa thêm ở đầu/đuôi. Với *dangling text* không khớp ebook, kiểm tra chặt độ dài và giữ nguyên số lượng từ (`word_count_diff == 0`).
  - Hiệu quả: đạt điểm đánh giá 8.72/10 (so với 7.03/10 của model spell-check VSEC); fine-tune OCR trên dữ liệu này giảm word error từ **0.27 $\to$ 0.18**.
- **Cách triển khai cho `Flash v7.0` & `ViToneFix v2`:**
  - Không đưa LLM lên trình duyệt, mà dùng quy trình này **offline** để mở rộng bộ dữ liệu huấn luyện từ các PDF scan tiếng Việt chất lượng thấp (sách cũ, tài liệu hành chính có sẵn bản Word/HTML):
    - Sinh cặp `(OCR nhiễu từ Flash v6.0, Ground Truth chuẩn dấu)` để train **ViToneFix v2** học đúng **phân phối lỗi thật** của chính Flash v6.0 (thay vì chỉ gán nhiễu dấu ngẫu nhiên!).
    - Giữ nguyên kiểm tra **bảo toàn số từ (`len(words_out) == len(words_in)`)** trong thuật toán cắt của Paper #01 làm luật hậu kiểm cho dữ liệu train ViToneFix v2 để không làm lệch căn chỉnh âm tiết.

---

### Ý tưởng #7 (Paper #05 — `1709.07104`): Phân rã 2 trục Diacritic Type-1 (Hình thái chữ cái) vs Type-2 (Thanh điệu)
- **Kỹ thuật lõi:**
  - Phân tích định lượng cho thấy **95%** từ tiếng Việt có dấu và **80%** rơi vào trạng thái nhập nhằng khi bỏ dấu.
  - Chia dấu tiếng Việt thành **2 nhóm trực giao**:
    - **Type-1 (Chữ cái phụ âm/nguyên âm biến thể):** `a→{a,ă,â}`, `e→{e,ê}`, `o→{o,ô,ơ}`, `u→{u,ư}`, `d→{d,đ}`.
    - **Type-2 (Thanh điệu):** `{ngang, huyền, sắc, hỏi, ngã, nặng}`.
- **Cách triển khai nâng cấp Aux Head của Flash v7.0 & Output Head của ViToneFix v2:**
  - Hiện tại Flash v6.0 đã có *Aux Tone-Head* (nhưng chủ yếu cho 6 thanh điệu). Trong **Flash v7.0** và **ViToneFix v2**, có thể nâng cấp thành **Factorized Auxiliary Heads (Base Char + Type-1 Shape + Type-2 Tone)**:
    - Ví dụ trong **ViToneFix v2**: thay vì chỉ phân loại trên không gian phẳng ~134 ký tự tiếng Việt (hoặc chỉ 6 thanh), dự đoán đồng thời **Type-1 class (4 lớp: none / breve-horn / circumflex / bar)** và **Type-2 tone class (6 lớp)** rồi hợp nhất hợp lệ trước khi lọc qua `am_tiet_vi.txt`.
    - Điều này giúp giảm không gian nhầm lẫn ở mỗi nhánh từ $18$ biến thể của chữ `a` xuống còn $3 \times 6$, đặc biệt hữu ích khi dấu mũ (`â/ă`) rõ nhưng dấu thanh (`á/à`) mờ hoặc ngược lại!

---

## 3. Lộ trình tích hợp đề xuất (Tối ưu cho $\le 15$ MB INT8 ONNX & 1× Colab T4)

1. **Cho `Flash OCR v7.0` (~9.1 MB INT8 ONNX, giữ nguyên kiến trúc suy luận):**
   - **(A) Train-only GTC-NRTR Teacher Distillation** (Paper #10): Gắn Transformer-Attention Decoder làm teacher cho `RepSVTREncoder` + `CTC head` trong lúc train (chỉ tốn thêm ~15% thời gian trên T4, **+0 MB** khi export ONNX).
   - **(B) Data Augmentation & Corpus mới**: Thêm `UIT-HWDB` + `VieBookRead` (Paper #01, #02) + **Beta($\alpha,\beta$) Ink/Paper Color Transferring** + batch tập trung `á/à`, `ủ/ư`, `ị/!`, chữ số.
   - **(C) Factorized Aux Head (Type-1 Shape + Type-2 Tone)** (Paper #05) & **NFC Grapheme-Cluster Evaluation** (Paper #06).

2. **Cho `ViToneFix v2` (từ 1.03 MB $\to$ ~1.4–1.8 MB INT8 ONNX, tổng hệ thống vẫn $\le 11$ MB $< 15$ MB):**
   - **(A) Vietnamese Phonological Attention Bias 8-d** (Paper #11): Bổ sung ma trận cặp âm vị $P \in \{0,1\}^{L \times L \times 8}$ + MLP 552 params/layer (**+0.002 MB**) + **Learnable Scalar Residual** $\sigma(\alpha) t_i$.
   - **(B) Thay lớp Conv bằng Acausal Dilated TCN (A-TCN)** (Paper #07): $k=5$, dilation $d \in \{1, 2, 4\}$ + LayerNorm để mở rộng ngữ cảnh $\pm 10$ từ mà chạy cực nhanh trên WASM CPU.
   - **(C) Train trên Real OCR Error Pairs** (Paper #01) + **Visual Margin Gate chống Real-Word Error** (Paper #06, #11): Chỉ sửa các từ hợp lệ trong `am_tiet_vi.txt` khi hiệu xác suất Top-1/Top-2 của Flash OCR thấp ($\Delta p < \tau$) để tránh sửa nhầm tên riêng hoặc từ đồng âm khác dấu.
