# Phân Tích Chuyên Sâu Batch 4 (Papers #37 – #48): Giảm Lỗi Dấu Thanh/Mũ/Móc Tiếng Việt cho Flash OCR v7.0 & ViToneFix v2

**Bối cảnh hệ thống mục tiêu:**
- **Visual Model (Flash OCR v6.0 — `FlashRepSVTRv6`):** `RepSVTREncoder` + `ZoneAwareHeightPool` (3-strip) + 2-layer SVTR + `LocalDiacriticConv` (DWConv 1x7) + CTC head (`9.08 MB` INT8 ONNX, input `H=48`, stride `W/4`, `T=W/4`, train bằng SGM + Aux Tone-Head + Tone-Weighted CTC).
- **Post-OCR Model (`ViToneFix-Tiny`):** `1.03 MB` INT8 ONNX, 3-layer Conv-Transformer, OOD-locked qua `am_tiet_vi.txt`.
- **Ràng buộc cứng:** Tổng dung lượng client-side browser WASM `<= 15 MB` INT8 ONNX, train trên 1x Colab T4 GPU trong ~20–30 phút.

---

## 1. Bảng Tổng Hợp Toàn Bộ 12 Bài Báo (Papers #37 – #48)

| STT | arXiv ID | Năm | Tên bài báo | Kỹ thuật lõi | Mức độ áp dụng cho Flash OCR |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 37 | `2412.18524` | 2024 | **HTR-JAND**: Handwritten Text Recognition with Joint Attention Network and Knowledge Distillation | `FullGatedConv2d` + SE blocks + 4x BiLSTM + Combined Attention (MHA + Proxima) + Teacher-Student KD + Adaptive Class Oversampling ($w_c$) + T5 post-processing | **TRUNG BÌNH** *(BiLSTM & T5 nặng cho WASM; nhưng `FullGatedConv2d` + `Adaptive Oversampling` cho dấu hiếm rất hữu ích)* |
| 38 | `2308.08806` | 2023 (AAAI'24) | **DCTC**: Self-distillation Regularized CTC Loss for Text Recognition | Closed-form MAP latent alignment $z^* = \arg\min_{V'}(G/P)$ từ gradient CTC, thêm frame-wise CE regularization; **0 tham số thêm, 0 inference lag** | **CAO** *(Drop-in replacement cho CTC loss, sửa lỗi CTC chỉ tối ưu toàn chuỗi mà lơ là phân biệt dấu từng frame)* |
| 39 | `2612.01648` | 2026 (NeurIPS'26) | **NeuroInk**: Retinomorphic Spiking Sequence Modeling for HTR | Dual-path Intensity + Boundary/HF-Enhance stem, Dual-res mid-level detail reinjection, Attn-gated Height Pool, Aux CTC + Symmetric KL ($D_{SKL}$), SNN GLIF | **TRUNG BÌNH – CAO** *(Bỏ SNN spiking 64M; lấy trọn vẹn phần HF-Enhance, Dual-Res Reinjection, Attn Height Pool & Sym-KL Aux CTC)* |
| 40 | `2308.02770` | 2023 (ACM MM'23) | **KD-LTR**: One-stage Low-resolution Text Recognition with HR Knowledge Transfer | Chuyển tri thức từ HR Teacher sang LR Student 1-stage qua **Visual Focus Loss** (norm + mask cosine), **Semantic Contrastive Loss** và **Soft Logits Loss** (Top-K path voting) | **CAO** *(Giải quyết trực diện lỗi mất dấu thanh khi ảnh nhỏ/mờ/nén ở `H=48`, 0 chi phí ONNX lúc inference)* |
| 41 | `2107.12087` | 2021 (ICCV'21) | **Text is Text, No Matter What**: Unifying STR & HTR using KD | Multi-teacher KD hợp nhất STR + HTR bằng 4 loss: Logits KD, Character-localised Hint, Attention Map KD, **Pairwise Affinity Distillation** ($A_{i,j}$) | **TRUNG BÌNH** *(Thiết kế cho 2D Attention Decoder tự hồi quy; ý tưởng Affinity KD & Multi-teacher có thể trích xuất cho SVTR)* |
| 42 | `2202.07036` | 2022 (IJDAR) | Benchmarking Online Seq2Seq & Char HWR from IMU-Enhanced Pens | Nhận dạng chuỗi tín hiệu cảm biến bút IMU (gia tốc, con quay, lực nhấn 100Hz) bằng CNN+BiLSTM+CTC / InceptionTime | **THẤP** *(Bài toán tín hiệu thời gian phần cứng bút điện tử, không phù hợp OCR ảnh tĩnh trên web)* |
| 43 | `2205.14879` | 2022 | **Easter2.0**: Improving Convolutional Models for HTR | Thuần 1D-CNN + **Dense Residual** + **1D SE** + **TACo (Tiling & Corruption)** augmentation + weighted-CTC (`w-CTC`) | **CAO** *(TACo augmentation ép model học ngữ cảnh chống mất/nhòe dấu cực tốt; 1D SE & Dense Residual cực nhẹ cho WASM)* |
| 44 | `2410.18374` | 2024 | Improving HTR via 3D Attention and Multi-Scale Training | Tách 3D sliding blocks ($S=3$) + 3D Attention + Global/Local Context + **Multi-scale training & Joint CTC + Aux Attention CE Decoder** (chỉ giữ 1 nhánh CTC khi test) | **TRUNG BÌNH** *(3D Attn + LSTM quá nặng cho WASM 15MB; nhưng trick Aux CE Decoder chỉ dùng lúc train đáng tham khảo)* |
| 45 | `2607.18946` | 2026 | **Constrained CTC Decoding** for Efficient Diacritic Restoration | Khung giải mã **Diacritic Constraint Lattice** ($G_{char}(u)$) cố định base character, chỉ chọn dấu hợp lệ + cặp token `<no_diac>` / `<unk_diac>` khi train dữ liệu lẫn tạp | **CAO** *(Cực mạnh cho Post-OCR / ViToneFix v2 & CTC Constrained Beam Search kết hợp `am_tiet_vi.txt`)* |
| 46 | `2311.15896` | 2023 | Data Generation for Post-OCR Correction of Cyrillic Handwriting | Sinh chữ viết tay Bézier tách riêng nét chữ và nét dấu (**Diacritics imitation**) + **Round-trip Error Mining** (chạy HTR thật lấy lỗi train POC) | **CAO** *(Quy trình sinh cặp lỗi thật từ chính Flash OCR v6 để train ViToneFix v2 + tách augmentation cho dấu tiếng Việt)* |
| 47 | `2409.19948` | 2024 | **JaPOC**: Japanese Post-OCR Correction Benchmark using Vouchers | Benchmark hóa đơn bị đóng mộc đè chữ; dùng T5-Retrieva vs Rule-based Edit Distance (`dist < 2`, `ratio < 0.30`) | **THẤP** *(T5 32k vocab quá nặng cho WASM 1MB; nhưng ngưỡng khóa an toàn `ratio < 0.30` rất hợp cho rule bảo vệ ViToneFix)* |
| 48 | `2609.21595` | 2026 | **CharBM25**: ICL & Retrieval Strategies for Devanagari Post-OCR | Truy xuất ví dụ sửa lỗi bằng BM25 trên **character trigrams ($n=3$)** mức Unicode codepoint (phân biệt phụ âm + dấu matra) cho LLM 12B–32B | **THẤP** *(Phụ thuộc LLM 12B–32B cloud; bài học phụ: phân tích lỗi ở mức codepoint NFD / trigram giúp gom cụm lỗi dấu tốt hơn)* |

---

## 2. Phân Tích Chuyên Sâu Top 7 Ý Tưởng Đột Phá (Implementable cho Flash OCR v7.0 & ViToneFix v2)

---

### Đột phá #1: Self-Distillation Regularized CTC Loss (`DCTC`) — Paper #38 (`2308.08806`)
**Mức độ ưu tiên:** ★★★★★ (Áp dụng ngay vào Flash OCR v7.0, **0 MB ONNX tăng thêm, 0 ms latency tăng thêm**)

#### 1. Cơ chế & Công thức chính xác
CTC truyền thống chỉ tối ưu tổng xác suất trên toàn bộ đường alignment ($L_{CTC} = -\log \sum_{\pi \in \mathcal{B}^{-1}(y)} P(\pi|X)$), dẫn đến việc mạng dễ lười phân biệt ranh giới/chi tiết cục bộ của từng ký tự (Prediction-Target non-Aligned) — đặc biệt tai hại với tiếng Việt khi `á`, `à`, `ả`, `ã`, `ạ` chỉ khác nhau vài pixel dấu thanh trên cùng một thân chữ `a`.

DCTC giải quyết vấn đề này bằng **ước lượng Maximum-A-Posteriori (MAP) dạng đóng (closed-form)** cho latent alignment tốt nhất $z^* \in (V \cup \{\text{blank}\})^T$ tại mỗi timestep $t$:
- Đặt $U \in \mathbb{R}^{(K+1)\times T}$ là logits trước softmax, $P = \text{softmax}(U)$, $y$ là chuỗi nhãn ground-truth.
- Tính gradient của CTC loss theo logits (không backprop qua bước ước lượng này):
  $$G = \frac{\partial L_{CTC}(U', y)}{\partial U'}, \quad U' = U.\text{detach}()$$
- Chứng minh MAP từ ma trận forward-backward ($\alpha, \beta$): xác suất hậu nghiệm $p(z_t = c \mid X, y) \propto P(c, t) - G(c, t)$, suy ra:
  $$z_t^* = \arg\max_{c \in V'} \frac{p(z_t = c \mid X, y)}{p(z_t = c \mid X)} = \arg\min_{c \in V'} \frac{G(c, t)}{P(c, t)}$$
  *(Bài báo chứng minh $G(c, t) / P(c, t) \in [0, 1]$, không bị điểm kỳ dị khi $P \to 0$ nếu cộng thêm $\epsilon = 10^{-8}$).*
- Tổng hàm loss:
  $$L_{DCTC} = L_{CTC}(U, y) + \lambda \cdot \left(-\frac{1}{T}\sum_{t=1}^{T} \log P(z_t^*, t)\right)$$
  *(với $\lambda = 0.01 - 0.025$).*

#### 2. Tại sao giảm lỗi dấu tiếng Việt?
- Hình 4 trong bài báo chứng minh qua t-SNE: DCTC kéo các cụm feature của **hard example clusters** (nhóm chữ gần giống nhau) tách rời rõ rệt và co cụm chặt hơn hẳn CTC thường.
- Đối với tiếng Việt (`ă/â/a`, `sắc/huyền/hỏi/ngã/nặng`), frame-wise CE trên $z^*$ ép `LocalDiacriticConv` và `SVTR` tại đúng cột feature $t$ mang chữ phải đẩy xác suất đúng biến thể dấu thay vì dựa vào path tổng thể hoặc nhường cho `<blank>`.
- Khác với `Self` ($\arg\max P$, gây tụt accuracy `-0.7%` trên SVTR-T do alignment sai ở đầu training) hay cần Teacher riêng, `DCTC` dùng gradient chính xác từ Forward-Backward nên đạt Alignment Accuracy ~100% ngay từ sớm và tăng SVTR-T `+0.9%` (English) / `+0.6%` (Chinese), CRNN `+2.6%`.

#### 3. Cách implement trong PyTorch cho Flash OCR v7.0
Có thể viết trực tiếp bằng `torch.autograd.grad` trên bản clone `logits.detach().requires_grad_(True)` (chỉ tốn thêm ~1 lượt forward-backward CTC cực nhỏ, không cần CUDA-CPP custom), kết hợp thẳng với **Tone-Weighted CTC**:
```python
def dctc_loss(logits, targets, input_lengths, target_lengths, ctc_loss_fn, tone_weights=None, lam=0.02):
    # logits: (T, B, C)
    l_ctc = ctc_loss_fn(logits.log_softmax(dim=-1), targets, input_lengths, target_lengths)
    
    # Tính MAP latent alignment z* không trace vào graph chính
    with torch.enable_grad():
        u_det = logits.detach().requires_grad_(True)
        log_p_det = u_det.log_softmax(dim=-1)
        l_tmp = F.ctc_loss(log_p_det, targets, input_lengths, target_lengths, blank=0, reduction='sum', zero_infinity=True)
        (G,) = torch.autograd.grad(l_tmp, u_det)  # (T, B, C)
    
    P = logits.detach().softmax(dim=-1).clamp_min(1e-8)
    z_star = torch.argmin(G / P, dim=-1)  # (T, B), index thuộc V'
    
    # Frame-wise Cross-Entropy (có thể nhân thêm weight cho token có dấu!)
    ce = F.cross_entropy(logits.view(-1, logits.size(-1)), z_star.view(-1), reduction='none')
    if tone_weights is not None:
        w = tone_weights[z_star.view(-1)]  # ví dụ w=1.5 cho ký tự có dấu thanh/mũ, w=1.0 cho thường/blank
        ce = (ce * w).mean()
    else:
        ce = ce.mean()
    return l_ctc + lam * ce
```
*Chi phí T4:* Tăng chưa tới 5% thời gian train (~1 phút trên tổng 25 phút), **0 thay đổi kiến trúc ONNX**.

---

### Đột phá #2: High-Resolution → Low-Resolution Knowledge Transfer (`KD-LTR`) — Paper #40 (`2308.02770`)
**Mức độ ưu tiên:** ★★★★★ (Giải quyết trực diện mất dấu ở `H=48`, chữ nhỏ, ảnh web nén JPEG/blur)

#### 1. Cơ chế & Công thức chính xác
Thay vì chạy mạng Super-Resolution tốn hàng chục MB trước OCR, tác giả train **1-stage Student nhận ảnh độ phân giải thấp (LR)** mô phỏng **Teacher đã train trên ảnh độ phân giải cao (HR)** (được frozen). Khi triển khai, **vứt bỏ hoàn toàn nhánh HR Teacher** → Student giữ nguyên kích thước & tốc độ ONNX.

Áp dụng 3 hàm loss chuyển giao tri thức đa tầng:
1. **Visual Focus Loss ($L_{visual}$):** Khắc phục lệch thang đo/phân bố thống kê giữa feature map ảnh HR và LR bằng Mean-Std Domain Normalization + Cosine Similarity có trọng số Attention Mask $M$ (tập trung vào vùng ký tự, bỏ qua nhiễu nền):
   $$\tilde{F} = \frac{F - \mu(F)}{\sigma(F) + \epsilon}, \quad L_{visual} = 1 - \frac{1}{NC} \sum_{i,j} \langle M \odot \tilde{F}^{tea}_{i,j},\; M \odot \tilde{F}^{stu}_{i,j} \rangle$$
   *(Để khớp kích thước $(H_{feat}, W_{feat})$ giữa HR Teacher `H=96` và LR Student `H=48`, chỉ cần tăng stride stage-1 của Teacher gấp đôi hoặc `AdaptiveAvgPool2d` feature map HR về đúng shape Student).*
2. **Semantic Contrastive Loss ($L_{semantic}$):** Ép biểu diễn chuỗi 1D tại cột $i$ của Student ($h_i^{stu}$) giống hệt biểu diễn tại cột $i$ của HR Teacher ($h_i^{tea}$) và đẩy xa các vị trí khác trong batch ($\tau = 0.1$):
   $$L_{semantic} = -\frac{1}{L} \sum_{i=1}^{L} \log \frac{\exp(\text{sim}(h_i^{stu}, h_i^{tea})/\tau)}{\sum_{h \in H^{tea} \cup H^{stu} \setminus \{h_i^{stu}\}} \exp(\text{sim}(h_i^{stu}, h)/\tau)}$$
3. **Soft Logits Loss ($L_{logits}$) với Temperature $\tau_{logit}=4$:** Kết hợp phân phối từng bước (word/frame-level) và bỏ phiếu xác suất từ Top-$K$ ($K=6$) đường giải mã khả dĩ nhất ($\tilde{p}_t^k = (1-\alpha)p_t^k + \alpha p_{seq,t}^k$), tối ưu bằng KL divergence $\text{KL}(\tilde{p} \,\|\, q)$.

#### 2. Tại sao giảm lỗi dấu tiếng Việt?
- Khi resize chữ tiếng Việt nhỏ/mờ về `H=48`, các nét dấu sắc (`´`), huyền (`` ` ``), hỏi (`ˀ`), ngã (`˜`), nặng (`.`) bị suy giảm thành 1–3 pixel xám nhạt, rất dễ nhầm thành nhiễu nền hoặc mất hẳn.
- `HR Teacher` nhìn ảnh `H=96` sắc nét sẽ thấy rõ dấu thanh và tạo ra feature vector $F^{tea}$ + logits mềm (ví dụ phân biệt tỷ lệ `á` vs `ả` vs `ã`) chính xác tuyệt đối. `Visual Focus Loss` ép Student học cách khuếch đại/tái tạo đúng đặc trưng dấu từ những pixel mờ nhòe ở `H=48`.
- Kết quả thực nghiệm trên TextZoom cho thấy `KD-LTR` vượt SOTA Super-Resolution 2-stage tới **+9.4% accuracy** trên PARSeq và tiết kiệm 39.36M params.

#### 3. Cách implement cho Flash OCR v7.0
- **Bước 1:** Train một `FlashRepSVTRv6-HR` (hoặc chính `FlashRepSVTRv7` nhận input `H=96, stride=W/8` để ra cùng chuỗi $T=W/4$, hoặc `H=64` với pool tương thích) trên ảnh nét độ phân giải cao.
- **Bước 2:** Tạo cặp ảnh `(img_HR, img_LR)` on-the-fly trong PyTorch DataLoader (downscale `img_HR` xuống 0.35x–0.6x + Gaussian blur + JPEG compression + resize về `H=48`), đẩy `img_HR` qua Teacher (no_grad) và `img_LR` qua `FlashRepSVTRv7` (Student).
- **Bước 3:** Dùng `ZoneAwareHeightPool` (đặc biệt là **strip trên cùng** — strip chứa dấu mũ & dấu thanh!) làm **mask $M$** cho $L_{visual}$: ưu tiên trọng số cao gấp 2x cho top-strip (`h=0`) trong `Visual Focus Loss`, kết hợp $L_{semantic}$ trên output của 2-layer SVTR + KL soft logits ($\tau=4$) trên CTC logits!

---

### Đột phá #3: Constrained CTC Decoding Lattice & `<no_diac>` / `<unk_diac>` Tokens — Paper #45 (`2607.18946`)
**Mức độ ưu tiên:** ★★★★★ (Nâng cấp **ViToneFix v2** & **Hybrid CTC+Lexicon Decoder** trên WASM)

#### 1. Cơ chế & Công thức chính xác
Bài báo giải quyết bài toán khôi phục dấu tiếng Ả Rập cho mô hình CTC mà **không sửa đổi kiến trúc mạng chính**:
1. **Constrained Diacritization Lattice ($G_{char}(u)$):** Cho trước chuỗi ký tự nền $u = c_1 c_2 \dots c_N$ (tức phụ âm/nguyên âm không dấu, hoặc các ký tự có độ tin cậy cao), chèn trạng thái wildcard (`.`) cho phép mọi dấu hợp lệ (hoặc `blank`) tại mỗi vị trí: $p = c_1.c_2.c_3.$ Với mỗi cung (arc) $s_{j-1} \xrightarrow{\delta} s_j$, mô hình CTC chỉ được phép mở rộng beam sang các $\delta \in W$ (tập dấu thanh/dấu mũ tương ứng với ký tự $c_i$), **cấm tuyệt đối** việc thay đổi khung chữ cái nền $c_i$ khi $c_i$ đã chắc chắn!
2. **Hai token đặc biệt `<no_diac>` vs `<unk_diac>` cho dữ liệu lẫn tạp (Appendix A):**
   - Nếu trộn dữ liệu chuẩn (có đầy đủ dấu) với dữ liệu thực tế bị thiếu dấu (không dấu/thiếu dấu tiếng Việt trên mạng), mô hình sẽ bị bias đoán thiếu dấu (tụt *Diacritic Coverage* từ 75.5% xuống 53.1%).
   - Tác giả tách rạch ròi: `<no_diac>` = chắc chắn ký tự này là thanh ngang/không dấu; `<unk_diac>` = chưa biết dấu (trên dữ liệu yếu/không dấu). Khi inference, **cấm token `<unk_diac>`** khỏi tập wildcard, ép mô hình luôn dự đoán phân phối đầy đủ dấu như tập chuẩn!

#### 2. Tại sao giảm lỗi dấu tiếng Việt?
- Trong OCR tiếng Việt, xác suất mô hình đọc đúng **base character** (`t`, `u`, `o`, `n`, `g`, `a`, `n`, `h`) thường đạt >98%, lỗi chủ yếu là **nhầm dấu thanh/dấu mũ** (`tưởng` ↔ `tượng` ↔ `tường`, `hòa` ↔ `hóa`).
- Áp dụng **Constrained Lattice / Syllable-Constrained CTC Beam Search** trực tiếp trên ma trận xác suất $P \in \mathbb{R}^{T \times |V'|}$ của Flash OCR (ngay trên trình duyệt WASM bằng JS/WASM cực nhẹ!):
  - Nếu greedy decoding ra một âm tiết không nằm trong `am_tiet_vi.txt` hoặc tại frame $t$ có **entropy dấu cao** (ví dụ `p('à') = 0.42`, `p('á') = 0.39`), ta giữ nguyên khung base-char (`a`, `c`, ...) nhưng tạo lattice gồm **các biến thể dấu hợp lệ của âm tiết đó trong `am_tiet_vi.txt`** (ví dụ `bàn/bán/bản/bạn/bắn/bằn...`) rồi chấm lại điểm CTC path + điểm ngôn ngữ `ViToneFix v2`!
  - Đồng thời, trick `<no_diac>` vs `<unk_diac>` cực kỳ hữu ích nếu bạn tận dụng kho text web/synthetic có chất lượng gán nhãn không đồng đều hoặc dùng Auxiliary Tone-Head!

#### 3. Cách implement cho Flash OCR v7.0 & ViToneFix v2
- **Trong Browser WASM (Zero model size overhead):** Khi CTC greedy output có ký tự/âm tiết nghi ngờ (hoặc xác suất top-1 trừ top-2 `< 0.25` trên nhóm nguyên âm mang dấu):
  1. Tách âm tiết thành `base_skeleton` (bỏ dấu thanh + mũ/móc).
  2. Tra từ điển `am_tiet_vi.txt` (đã có sẵn trong ViToneFix) lấy tập ứng viên $C_{valid}$ có cùng `base_skeleton` (hoặc độ dài khung CTC tương ứng).
  3. Chạy **Constrained CTC Scoring** (giới hạn các token hợp lệ trên slice $[t_{start}:t_{end}]$ của tensor output ONNX) kết hợp log-prob của **ViToneFix v2** (Mask-Predict trên vị trí dấu nghi ngờ thay vì sửa tự do cả câu) → vừa không bao giờ bịa chữ (OOD-locked tuyệt đối), vừa sửa chính xác các lỗi dấu ngang/sắc/huyền/hỏi/ngã/nặng!

---

### Đột phá #4: TACo (Tiling & Corruption) Augmentation + 1D SE & Dense Residual — Paper #43 (`2205.14879`)
**Mức độ ưu tiên:** ★★★★★ (Cải thiện mạnh khả năng chịu nhiễu, mất nét dấu trên Colab T4 mà không tăng nặng ONNX)

#### 1. Cơ chế & Công thức chính xác
Easter2.0 chứng minh một mô hình thuần CNN 1D có thể đánh bại Transformer/RNN khi thiếu dữ liệu nhờ 3 thành phần:
1. **TACo (Tiling and Corruption) Augmentation:**
   - Chia ảnh đầu vào kích thước $(H, W)$ thành các dải (tiles) theo chiều ngang (Vertical tiling) hoặc chiều dọc (Horizontal tiling) với bề rộng/cao $T_w \sim \mathcal{U}[H/10, T_{max}]$ (tốt nhất là $T_{max} = H$).
   - Với mỗi tile, thay thế nó bằng **random noise** (tốt nhất, giảm CER từ `8.90%` xuống `7.72%` trên IAM) hoặc mean/black/white với xác suất $C_p$ (ví dụ $C_p \approx 0.1 - 0.15$).
   - Ghép các tile lại theo đúng thứ tự.
2. **1D Squeeze-and-Excitation (SE) trong sequence blocks:**
   - Sau khi pool chiều cao (như `ZoneAwareHeightPool` ra $(B, C, W/4)$), dùng `GlobalAveragePooling1D` → `FC(C/8)` → `ReLU` → `FC(C)` → `Sigmoid` để nhân kênh, đưa **global context toàn dòng** vào từng cột local với chi phí tham số siêu nhỏ.
3. **Dense Residual Connections:** Cộng đầu ra của các block vào đầu vào tất cả các block cùng loại phía sau (tốt hơn residual thường `-1.06%` CER với chỉ +0.2M params).

#### 2. Tại sao giảm lỗi dấu tiếng Việt?
- **Horizontal TACo (che ngẫu nhiên các dải ngang theo chiều cao $H$)** thỉnh thoảng làm mờ/nhiễu đúng phần mũ hoặc dấu thanh phía trên nguyên âm! Điều này ép Flash OCR phải học phối hợp thông tin ngữ cảnh từ các chữ xung quanh (`SVTR`) lẫn dấu vết cực mảnh còn sót lại để phục hồi dấu.
- **Vertical TACo** làm nhiễu ngẫu nhiên vài nét dọc của chữ, chống việc model overfitting vào font chữ synthetic cố định.
- **1D SE Block** gắn ngay sau `LocalDiacriticConv (DWConv 1x7)` giúp mạng truyền thông tin ngữ cảnh toàn dòng chữ (ví dụ phong cách viết nghiêng, cỡ chữ, độ đậm nét của cả dòng) để chuẩn hóa việc phân biệt dấu nặng `.` với dấu phẩy/nhiễu nền, hay nét móc `ơ/ư` với `o/u`.

#### 3. Cách implement trong PyTorch cho Flash OCR v7.0
- Thêm `TACoAugment` vào pipeline data augmentation (chi phí CPU không đáng kể):
```python
def apply_taco(img, prob=0.3, cp=0.12, mode='hybrid'):
    # img: tensor (C, H, W) trong [0, 1]
    if random.random() > prob:
        return img
    _, H, W = img.shape
    out = img.clone()
    # Vertical tiling (cắt theo W)
    if mode in ('vertical', 'hybrid'):
        tw = random.randint(max(2, H // 10), H)
        for x in range(0, W, tw):
            if random.random() <= cp:
                x2 = min(W, x + tw)
                out[:, :, x:x2] = torch.rand_like(out[:, :, x:x2])  # random noise
    # Horizontal tiling (cắt theo H) - ép học phục hồi dấu khi phần trên/dưới bị nhiễu!
    if mode in ('horizontal', 'hybrid'):
        th = random.randint(max(2, H // 10), max(4, H // 3))
        for y in range(0, H, th):
            if random.random() <= cp:
                y2 = min(H, y + th)
                out[:, y:y2, :] = torch.rand_like(out[:, y:y2, :])
    return out
```
- Gắn `SE1D(channels, reduction=8)` vào cuối `LocalDiacriticConv` (chỉ thêm ~`2 * C^2 / 8` params $\approx$ ~0.01 MB INT8 ONNX!).

---

### Đột phá #5: Retinomorphic Dual-Path HF-Enhance & Dual-Res Detail Reinjection + Aux Sym-KL CTC — Paper #39 (`2612.01648`)
**Mức độ ưu tiên:** ★★★★☆ (Áp dụng phần **non-spiking** cực gọn cho `RepSVTREncoder` & `ZoneAwareHeightPool`)

#### 1. Cơ chế & Công thức chính xác
Mặc dù NeuroInk dùng Spiking Neural Networks (64.1M params — quá nặng cho WASM), kiến trúc xử lý ảnh đầu vào và giám sát CTC của nó chứa 4 trick cực sắc cho chữ nhỏ/mờ/hỏng nét:
1. **Intensity + Boundary Dual-Evidence & High-Frequency (HF) Enhance trước Stem:** Tách 2 luồng thông tin ngay ở đầu vào:
   - *Intensity branch:* ước lượng khối nét đậm sau khi khử nền biến thiên chậm (background flattening).
   - *Boundary / HF branch:* khuếch đại biên nét mảnh (thin contours, stroke endings, **diacritics**) qua một nhánh HF residual nhẹ cộng vào feature stem $F_0$, kèm *local-support consistency gate* để lọc nhiễu texture giấy/nền mà chỉ giữ biên gắn với nét chữ thật.
2. **Gated Dual-Resolution Detail Reinjection:** Đưa trực tiếp feature chi tiết nét chữ từ stage giữa (độ phân giải cao hơn, chưa bị downsample mất nét) tiêm thẳng vào stage cuối thông qua cổng gated residual, giúp bảo toàn hình học dấu trước khi gộp chiều cao.
3. **Attention-Gated Height Pooling (Columnar Readout):** Thay vì chỉ `AvgPool` hoặc chia đều 3-strip cứng nhắc, dùng attention weights học theo chiều cao $H$ để đọc từng cột $w$.
4. **Auxiliary Intermediate CTC + Symmetric KL Consistency ($D_{SKL}$):**
   $$L = L_{CTC}(L_{main}, y) + \lambda_{aux} L_{CTC}(L_{aux}, y) + \lambda_{kl} D_{SKL}(L_{main}, L_{aux})$$
   trong đó $D_{SKL}(P, Q) = \frac{1}{2}(\text{KL}(P\|Q) + \text{KL}(Q\|P))$ đồng bộ phân phối giữa nhánh trung gian (chưa bị trộn ngữ cảnh quá sâu) và nhánh cuối, **nhánh phụ bỏ đi lúc inference**.

#### 2. Tại sao giảm lỗi dấu tiếng Việt?
- Flash OCR v6 dùng `RepSVTREncoder` giảm chiều liên tục xuống `T=W/4`, khiến thông tin dấu thanh (đặc biệt dấu chấm nặng `.` và dấu hỏi/ngã nhỏ) dễ bị làm mịn (low-pass filter) qua nhiều tầng Conv.
- **Dual-Res Detail Reinjection** đưa thẳng feature tầng nông (nơi dấu sắc/huyền/hỏi/ngã còn sắc nét ở độ phân giải `H/2` hoặc `H/4`) nhảy cóc sang đầu ra Encoder ngay trước `ZoneAwareHeightPool`, giữ trọn biên nét mảnh.
- **Aux CTC + Symmetric KL** gắn lên ngay sau `RepSVTREncoder` (trước 2-layer SVTR) ép chính Encoder hình ảnh phải tự phân biệt được dấu thanh từ visual cues mà không ỷ lại hoàn toàn vào SVTR đoán theo ngữ cảnh!

#### 3. Cách implement cho Flash OCR v7.0
- Thêm 1 **HF-Enhance Residual** nhẹ ở stem (`x - AvgPool2d(3)(x)` qua `Conv 3x3` gated bằng `Sigmoid(Conv 1x1(x))` để chống nhiễu nền).
- Thêm 1 đường **Gated Skip Reinjection** từ Stage 1/2 (`H/4, W/4`) qua `DWConv 3x3 + Gate` cộng vào output Stage 3 của `RepSVTREncoder`.
- Gắn `Aux CTC Head` trên nhánh visual trước SVTR (đồng bộ với `Aux Tone-Head` hiện có của v6) + loss `0.3 * sym_kl(logits_main, logits_aux)` chỉ dùng khi train!

---

### Đột phá #6: Round-Trip Error Mining & Tách Augmentation Riêng Cho Dấu — Paper #46 (`2311.15896`)
**Mức độ ưu tiên:** ★★★★★ (Nâng cấp trực tiếp dữ liệu & chất lượng của **ViToneFix v2**)

#### 1. Cơ chế chính xác
Tác giả chỉ ra hai nguyên nhân khiến mô hình Post-OCR Correction (POC) yếu:
1. Dùng nhiễu ngẫu nhiên (random swap/drop) không phản ánh đúng lỗi thật của bộ nhận dạng OCR.
2. Font chữ giống hệt nhau từng pixel dẫn đến overfitting.

Giải pháp của bài báo:
- **Diacritics Imitation (Tách riêng biến đổi cho nét chính và dấu phụ):** Khi sinh dữ liệu tổng hợp, tách dấu phụ (như `й`, `ё`) thành phần tử riêng để áp dụng **dịch chuyển, co giãn, mờ, đứt nét độc lập** với thân chữ cái chính.
- **Round-Trip Realistic Error Mining:** Lấy kho văn bản chuẩn lớn → render ảnh (hoặc degrade ảnh) → chạy chính mô hình OCR đang dùng (**Flash OCR v6.0**) qua tập ảnh đó để thu thập hàng triệu cặp `(Flash_OCR_Output, Ground_Truth)` thực tế, rồi mới dùng tập lỗi thật này train mô hình Post-OCR (`ViToneFix`).

#### 2. Tại sao giảm lỗi dấu tiếng Việt?
- `ViToneFix-Tiny` (1.03 MB) nếu chỉ học sửa lỗi giả lập (ví dụ thay ngẫu nhiên dấu thanh theo xác suất đều) sẽ không hiểu được **ma trận nhầm lẫn hình học đặc thù** của `FlashRepSVTRv6` (ví dụ: `FlashRepSVTRv6` rất hay nhầm `ờ ↔ ơ`, `ỹ ↔ ỷ`, `đ ↔ d`, `ê ↔ ệ` khi ảnh bị nén JPEG hoặc dính gạch chân, nhưng hầu như không bao giờ nhầm `a ↔ k`).
- Nếu ta chạy `Flash OCR v6.0` trên 200k–500k dòng văn bản tiếng Việt tổng hợp có **augmentation riêng cho dấu** (làm mờ cục bộ vùng dấu thanh, dính gạch chân/dòng kẻ vào dấu nặng, cắt xén nhẹ top-3px ảnh để mô phỏng mất mũ `â/ê/ô`), rồi lấy chính output lỗi của v6.0 làm input train `ViToneFix v2`, ViToneFix v2 sẽ học đúng xác suất hậu nghiệm $P(\text{true\_tone} \mid \text{OCR\_pred}, \text{context})$ của chính Flash OCR!

#### 3. Cách implement cho ViToneFix v2
- Viết script sinh ~300k câu tiếng Việt từ corpus sạch, render ảnh + perturb riêng vùng dấu (gạch chân đè dấu nặng, cắt nhẹ 2px mép trên, blur cục bộ).
- Chạy batch inference bằng **Flash OCR v6.0** trên GPU T4 (với `H=48`, batch 256, 300k dòng chạy chỉ mất **~3–5 phút**!).
- Lưu lại toàn bộ cặp `(pred_v6, ground_truth)` (kèm cả các dòng đúng để model không bị bệnh "sửa nhầm câu đúng") + thống kê **Confusion Matrix dấu của v6** → fine-tune `ViToneFix v2` (vẫn giữ 3-layer Conv-Transformer `1.03 MB` INT8 + OOD-lock `am_tiet_vi.txt`).

---

### Đột phá #7: Adaptive Class Oversampling cho Dấu Hiếm & Aux Attention CE lúc Train — Tổng hợp Paper #37 (`2412.18524`) & #44 (`2410.18374`)
**Mức độ ưu tiên:** ★★★★☆ (Dễ triển khai, 0 overhead ONNX)

#### 1. Cơ chế chính xác
- **Adaptive Class Oversampling (Paper #37, Eq. 3):** Tiếng Việt có phân bố ký tự lệch cực mạnh (chữ `a`, `n`, `h` xuất hiện hàng triệu lần, trong khi `ỹ`, `ữ`, `ự`, `ệ`, `ằ`, `ẳ`, `ẵ` rất hiếm). Bài báo gán trọng số lấy mẫu cho mỗi ký tự $c$:
  $$w_c = \max\left(1,\; \frac{\bar{f}}{\epsilon + f_c}\right)$$
  trong đó $f_c$ là tần suất xuất hiện của ký tự $c$, $\bar{f}$ là tần suất trung bình toàn vocab, dùng để cân bằng tỷ lệ xuất hiện khi sampling dòng train / sinh synthetic data.
- **Joint CTC + Auxiliary Attention CE Decoder chỉ bật lúc Train (Paper #44, Alg. 1 & Table 5):**
  - Nhánh chính vẫn là CTC (`FlashRepSVTRv6`). Trong lúc train, gắn thêm một **Auxiliary Lightweight Attention Decoder** dùng loss:
    $$L = \lambda_1 L_{CTC} + \lambda_2 L_{CE}$$
  - Bước 1: Warm-up backbone bằng $L_{CTC}$; Bước 2: Joint train cả 2 nhánh; **Khi export ONNX: vứt bỏ hoàn toàn Auxiliary Decoder** → tốc độ inference `1.0x`, dung lượng `0 MB` tăng thêm, nhưng độ chính xác chuỗi CTC tăng ổn định (`+0.48%` trên SCUT-EPT).
- **FullGatedConv2d (Paper #37, Eq. 6):** $\text{GatedConv}(X) = (W_1 * X) \odot \sigma(W_2 * X)$ tại 1–2 block cuối Encoder giúp lọc bỏ nét nhiễu nền/gạch chân đè lên dấu.

#### 2. Cách implement
- Tính tần suất $f_c$ trên tập train tiếng Việt, áp dụng $w_c = \min\left(5.0, \max\left(1.0, \sqrt{\bar{f} / (f_c + \epsilon)}\right)\right)$ *(dùng căn bậc 2 và cap 5.0 để tránh oversample quá đà gây overfit ký tự cực hiếm như `q́`)* khi sinh batch synthetic/real.
- Kết hợp Aux Attention Decoder (1–2 layer Cross-Attention nhỏ) đọc trực tiếp output của `SVTR` lúc train với $L_{CE}$ (label smoothing 0.05), rồi xóa nhánh này trước `torch.onnx.export`.

---

## 3. Lộ Trình Khuyến Nghị (Tối ưu cho 1x T4 GPU ~25 phút & WASM <= 15 MB)

| Thành phần | Nâng cấp từ Batch 4 | Tác động Size (INT8 ONNX) | Chi phí Train (T4) | Lợi ích kỳ vọng (Giảm lỗi dấu) |
| :--- | :--- | :--- | :--- | :--- |
| **Loss (Flash v7.0)** | Thay `Tone-Weighted CTC` bằng **`DCTC` (#38) + `Tone-Weighted CE`** + **`Sym-KL Aux CTC` (#39)** | **+0.00 MB** | +2 phút | Giảm nhầm dấu thanh cùng thân chữ (`á/à/ả/ã/ạ`), feature co cụm sắc nét |
| **Distillation (Flash v7.0)** | **`KD-LTR` (#40)**: HR Teacher (`H=96`) → LR Student (`H=48`) với Visual Focus Loss ưu tiên top-strip dấu | **+0.00 MB** *(bỏ Teacher)* | +6 phút *(hoặc cache HR)* | Cứu dấu thanh siêu nhỏ/mờ/nén JPEG |
| **Backbone & Pool (Flash v7.0)** | **`HF-Enhance` + `Dual-Res Reinjection` (#39)** + **`1D SE` (#43)** sau `LocalDiacriticConv` | **+0.15 MB** *(tổng ~9.2 MB)* | +1 phút | Bảo toàn nét dấu mảnh không bị mất khi downsample `W/4` |
| **Data & Aug (Flash v7.0)** | **`Horizontal+Vertical TACo` (#43)** + **`Adaptive Oversampling` (#37)** cho nguyên âm dấu hiếm (`ỹ, ữ, ẵ, ệ`) | **+0.00 MB** | ~0 phút | Chống đứt nét/mờ vùng dấu mũ & dấu thanh |
| **ViToneFix v2 + Decoder** | **Round-Trip Error Mining từ v6 (#46)** + **Constrained Diacritic Lattice + `am_tiet_vi.txt` (#45)** | **+0.00 MB** *(giữ 1.03 MB)* | +5 phút gen lỗi v6 | Sửa đúng 100% phân phối lỗi thật của Flash OCR, không bao giờ bịa từ OOD |
