# Phân Tích Chuyên Sâu Batch 2 (Bài 13 – 24): Giảm Lỗi Dấu Thanh & Dấu Mũ/Móc Tiếng Việt cho Flash OCR v7.0 & ViToneFix v2

**Bối cảnh hệ thống hiện tại:**
- **Visual OCR (`Flash OCR v6.0` / [`FlashRepSVTRv6`](file:///home/antigravity/tung116201013/sieu-ocr-v3-tron-bo/06-colab-training/flash_v6_0/model_v60.py#L98-L179)):** `RepSVTREncoder` ($H=48 \to H/16=3$, $W \to W/4$) $\to$ `EncoderWithZoneAwareSVTR` (3-strip `ZoneAwareHeightPool` + 2 lớp SVTR) $\to$ `LocalDiacriticConv` (DWConv `1x7`) $\to$ `Linear(256, 270)` + CTC Head (**9.08 MB INT8 ONNX**, train với 1D-SGM + Aux Tone-Head + Tone-Weighted CTC).
- **Post-OCR (`ViToneFix-Tiny` / [`ViToneFixTiny`](file:///home/antigravity/tung116201013/sieu-ocr-v3-tron-bo/06-colab-training/flash_v6_0/vitonefix_tiny.py#L127-L148)):** 3-layer Conv-Transformer (**1.03 MB INT8 ONNX**), hoạt động thuần trên chuỗi text + khóa từ điển `am_tiet_vi.txt`.
- **Giới hạn cứng:** Tổng dung lượng browser WASM $\le 15\text{ MB INT8 ONNX}$ (còn dư ~4.89 MB), huấn luyện trên **1x Colab T4 GPU trong ~20–30 phút**.

---

## 1. Bảng Tổng Hợp 12 Bài Báo Được Giao (Batch 2: #13 – #24)

| STT | arXiv ID | Năm | Tên bài báo | Kỹ thuật lõi | Mức độ áp dụng |
| :-: | :--- | :-: | :--- | :--- | :---: |
| 13 | `2411.15858` | 2024 | **SVTRv2**: CTC Beats Encoder-Decoder Models in Scene Text Recognition | Multi-Size Resizing (MSR), Feature Rearranging Module (FRM ngang+dọc), 2D Semantic Guidance Module (SGM, bỏ lúc infer) | **CAO** |
| 14 | `2205.00159` | 2022 | **SVTR**: Scene Text Recognition with a Single Visual Model | Progressive Overlapping Patch Embedding, Local ($7\times 11$) + Global Mixing, Height-Decreasing Merging (giữ nguyên $W$) | **TRUNG BÌNH** |
| 15 | `2305.14014` | 2023 | **CLIP4STR**: A Simple Baseline for STR with Pre-trained VLM | Dual Encoder-Decoder (CLIP ViT + Text Encoder) + PSM + Dual Predict-and-Refine Decoding (158M–1B params) | **THẤP** |
| 16 | `2103.06495` | 2021 | **ABINet**: Autonomous, Bidirectional and Iterative LM for STR | Blocking Gradient Flow (BGF), Bidirectional Cloze Network (BCN không self-attn, mask đường chéo $-\infty$), Gated Fusion + Iterative Correction + Ensemble Self-Training | **CAO** |
| 17 | `2207.06966` | 2022 | **PARSeq**: Scene Text Recognition with Permuted AR Sequence Models | Permutation Language Modeling (PLM) qua attention mask, 1-layer Visio-Lingual Decoder (Query-stream nhìn lại ảnh + ngữ cảnh) | **CAO** |
| 18 | `2209.03592` | 2022 | **MGP-STR**: Multi-Granularity Prediction for Scene Text Recognition | A3 spatial aggregation + Multi-Granularity Heads (Character + BPE + WordPiece) không cần LM riêng + Confidence Fusion | **CAO** |
| 19 | `2507.05595` | 2025 | **PaddleOCR 3.0** Technical Report (**PP-OCRv5**) | Dual-branch `PP-HGNetV2`/`PP-LCNetV3` + `GTC-NRTR` dẫn hướng `SVTR-HGNet` CTC + Pretrain Distillation + VLM Auto-Label & Edit-Distance Filter (mạnh cho Pinyin có dấu thanh) | **CAO** |
| 20 | `2305.10862` | 2023 | **Adversarial Attacks & Defenses** Survey | Tổng quan tấn công đối kháng ($L_0, L_2, L_\infty$) và phòng thủ trên CNN/ViT phân loại ảnh | **THẤP** |
| 21 | `2002.01276` | 2020 | **GTC**: Guided Training of CTC Towards Efficient and Accurate STR | Cô lập gradient CTC khỏi encoder (học biểu diễn từ Attention CE guidance) + GCN ($A_S \odot A_D$) gom frame lân cận trước CTC | **CAO** |
| 22 | `1907.09705` | 2019 | **2D-CTC** for Scene Text Recognition | Bảo toàn chiều cao $\tilde{H} \times \tilde{W}$ với Probability Map + Vertical Path Transition Map $\hat{\Psi}$ và quy hoạch động 2D | **TRUNG BÌNH** |
| 23 | `2405.09125` | 2024 | **HAAP**: Vision-context Hierarchical Attention AR with Adaptive Permutation | Implicit Permutation Neurons (IPN) giảm dao động train (Std 1.45% $\to$ 0.33%) + Cross-modal Hierarchical Attention (CHA) bỏ Iterative Refinement | **TRUNG BÌNH** |
| 24 | `1706.01487` | 2017 | **Visual attention models** for scene text recognition | CNN + Soft Visual Attention + LSTM Decoder + Prefix-LM Beam Search | **THẤP** |

---

## 2. Phân Tích Kỹ Thuật Chuyên Sâu Top 7 Đột Phá Áp Dụng Ngay Cho Flash OCR v7.0 & ViToneFix v2

### Đột phá #1 — SVTRv2 (`2411.15858`): 2D-SGM + FRM (Sắp xếp lại đặc trưng ngang–dọc) + MSR
- **Cơ chế & công thức cốt lõi:**
  1. **Feature Rearranging Module (FRM):** Giải quyết nghịch lý CTC ép cột dọc cứng nhắc. Tách ma trận ánh xạ $M \in \mathbb{R}^{\frac{W}{4} \times (\frac{H}{8}\times\frac{W}{4})}$ thành 2 bước nối tiếp trên feature 2D $F \in \mathbb{R}^{\frac{H}{8}\times \frac{W}{4}\times D_2}$:
     - *Horizontal rearranging* (theo từng hàng $i$):
       $$M_i^h = \sigma\left(F_i W_i^q (F_i W_i^k)^T\right), \quad F_i^h = \text{LN}\big(\text{MLP}(F_i^{h'}) + F_i^{h'}\big), \quad F_i^{h'} = \text{LN}(M_i^h F_i W_i^v + F_i)$$
     - *Vertical rearranging* (gộp cột $j$ bằng learnable token $T_s \in \mathbb{R}^{1 \times D_2}$):
       $$M_j^v = \sigma\left(T_s (F_{:,j}^h W_j^k)^T\right), \quad F_j^v = M_j^v F_{:,j}^h W_j^v$$
     (Ablation đạt **+2.46%** trên chữ nghiêng/xoay MO và **+0.72%** trên chuỗi cong/thường mà chỉ thêm một lượng tham số rất nhỏ).
  2. **2D Semantic Guidance Module (SGM) — 0 MB lúc inference:** Thay vì chỉ đọc ngữ cảnh trên chuỗi 1D đã pool, SGM lấy ngữ cảnh trái $S_i^l=\{c_{i-l_s},\dots,c_{i-1}\}$ và phải $S_i^r=\{c_{i+1},\dots,c_{i+l_s}\}$ ($l_s=5$), nén thành query $Q_i^l = \text{LN}(\sigma(T_l W_q (E_i^l W_k)^T) E_i^l W_v + T_l)$, rồi **cross-attend trực tiếp lên bản đồ 2D $F$**:
     $$A_i^l = \sigma\left(Q_i^l W_q (F W_k)^T\right), \quad F_i^l = A_i^l F W_v, \quad \tilde{Y}_i^l = F_i^l W_{sgm}$$
     Hàm mất mát: $\mathcal{L} = 0.1\,\mathcal{L}_{ctc} + 1.0\,\mathcal{L}_{sgm}$ với $\mathcal{L}_{sgm} = \frac{1}{2L}\sum_{i=1}^L (\text{CE}(\tilde{Y}_i^l, c_i) + \text{CE}(\tilde{Y}_i^r, c_i))$. Tăng **+5.11%** trên chữ bị che khuất/mờ (OST) mà khi xuất ONNX bỏ hoàn toàn SGM.
  3. **Multi-Size Resizing (MSR) & bỏ Absolute Pos-Enc:** Phân bucket theo tỷ lệ $R = W/H$ (`64x64`, `48x96`, `40x112`, `32 x floor(R)*32`), tăng **+15.3%** với chữ tỷ lệ vuông/ngắn ($R < 1.5$) so với ép cố định `32x128`.
- **Vì sao trị đúng lỗi dấu tiếng Việt:**
  - Chữ tiếng Việt in nghiêng (*italic*), chữ viết tay, hoặc ảnh chụp nghiêng góc luôn khiến **dấu thanh/mũ/móc ở dải trên (`top strip`) bị lệch ngang 1–2 cột $W/4$** so với thân nguyên âm ở dải giữa (`mid strip`). `ZoneAwareHeightPool` của Flash v6.0 gộp thẳng theo cột $j$, nên dễ ghép nhầm dấu của chữ sau vào chữ trước (hoặc mất dấu ở rìa). **FRM** cho phép dải trên tự dịch ngang nhẹ trước khi gộp cột dọc!
  - Khi Flash v6.0 đặt SGM sau `extract_seq` (đã pool 1D), gradient ngữ cảnh bị bóp nghẹt qua `ZoneAwareHeightPool`. Đặt **2D-SGM trực tiếp trên tensor `[B, 384, 3, W/4]`** buộc encoder phải giữ đặc trưng phân biệt thanh điệu theo ngữ cảnh ngay ở tầng 2D!
  - **MSR bucket** giúp các dòng ngắn 1–2 chữ (tiêu đề, nút bấm, nhãn bảng: `"Số"`, `"À"`, `"Mỹ"`) không bị kéo giãn ngang quá mức làm biến dạng dấu hỏi/ngã thành dấu ngã/sắc dẹt.
- **Cách cài đặt cho Flash v7.0 (PyTorch/ONNX):**
  - Trong `EncoderWithZoneAwareSVTR`, giữ `feat_2d = self.encoder(x)` (`[B, 384, 3, W/4]`). Trước `zone_pool`:
    - Thêm **Lightweight FRM** (`H=3`, dim thu gọn $128$ hoặc depthwise/grouped $W_q, W_k$): bước *Horizontal Self-Attn* theo từng strip trong 3 strip (`[B*3, W/4, 384]`, chi phí cực nhỏ vì $3$ hàng độc lập!) để căn lại vị trí dấu trên strip trên/dưới khớp với thân chữ strip giữa; sau đó `ZoneAwareHeightPool` đóng vai trò tương đương *Vertical Rearranging* có học vị trí 3 tầng! Ước tính chỉ thêm **~0.35 MB INT8 ONNX**, tốc độ trên WASM hầu như không đổi.
  - Chuyển `SemanticGuidanceModule` nhận đầu vào `feat_2d.flatten(2).transpose(1, 2)` (`[B, 3*(W/4), 384]`, **bỏ hoàn toàn khi gọi `strip_sgm_and_reparameterize()`** $\to$ **0 MB ONNX**).
  - Trong DataLoader training: nhóm batch theo aspect-ratio bucket (ví dụ giữ `H=48`, nhưng chuẩn hóa $W \in \{64, 128, 192, 256, 320, \dots\}$ sát với tỷ lệ thật + random aspect-ratio jitter nhẹ) và bỏ absolute positional encoding nếu dùng ở `svtr_encoder` (dùng 2 lớp `Grouped Conv 3x3` làm local positional bias như SVTRv2).

---

### Đột phá #2 — GTC (`2002.01276`) & PP-OCRv5 (`2507.05595`): Cô Lập Gradient CTC + Đồ Thị Tương Đồng Cục Bộ ($A_S \odot A_D$) + Data/Distillation Pinyin-Style
- **Cơ chế & công thức cốt lõi:**
  - **Vấn đề căn bản của CTC (GTC):** Một nhãn `"AB"` có vô số đường căn chỉnh CTC (`-AB`, `AAB`, `ABB`, `A-B`). Nếu cho gradient của $\mathcal{L}_{ctc}$ trực tiếp cập nhật backbone CNN/SVTR, backbone trở nên "dễ dãi", làm nhòe ranh giới nét ký tự theo trục $W$.
  - **GTC / PP-OCRv5 Dual-Branch Guidance:** Huấn luyện chung backbone với một nhánh **Attention/NRTR Decoder** tối ưu bằng Cross-Entropy ($\mathcal{L}_{ce}$), và **chặn hoặc giảm mạnh gradient từ $\mathcal{L}_{ctc}$ quay về backbone** (trong GTC gốc: encoder chỉ nhận gradient từ Attention CE, nhánh CTC+GCN học trên feature map đó; trong PP-OCRv5: nhánh `GTC-NRTR` dẫn hướng `SVTR-HGNet` qua feature/logit distillation và bỏ nhánh NRTR khi infer).
  - **GCN Sequence Aggregation (GTC):** Trước classifier CTC, gom thông tin các frame lân cận thuộc cùng một ký tự bằng đồ thị kết hợp **tương đồng ngữ nghĩa $A_S$** và **khoảng cách vị trí $A_D$**:
    $$A_S(i,j) = \frac{c_i \cdot c_j}{\|c_i\|\,\|c_j\|}, \quad A_D(i,j) = \frac{\exp(-|i-j| + \beta)}{\exp(-|i-j| + \beta) + 1}, \quad X = (A_S \odot A_D)\,H\,W_g$$
  - **Chiến lược dữ liệu & lọc nhãn của PP-OCRv5:** PP-OCRv5 đạt đột phá ở **Chinese Pinyin** (tổ hợp chữ Latin + 4 dấu thanh rất giống tiếng Việt!) và giảm **26%** lỗi chữ viết tay nhờ: (1) tổng hợp chữ hiếm/dấu thanh dễ nhầm; (2) dùng Teacher VLM/OCR mạnh gán nhãn giả + **lọc theo Edit Distance**; (3) **Pretrain Distillation** cho nhánh mobile/nhẹ.
- **Vì sao trị đúng lỗi dấu tiếng Việt:**
  - Lỗi phổ biến của CTC trên tiếng Việt là **nhân đôi hoặc nuốt dấu thanh của chữ có móc/mũ** (ví dụ `"ơ"` tách thành `"o"` + mảnh móc bên phải thành `"o'"`, `"ư"` bị cắt nửa, `"ă"` bị nhận thành `"a"` + dấu sắc kế bên) vì `LocalDiacriticConv` 1x7 dùng trọng số tĩnh bất biến theo nội dung ảnh!
  - Lớp **GCN $A_S \odot A_D$** trọng số động theo cosine similarity giữa các frame lân cận giúp những frame thuộc cùng một nguyên âm mang dấu (thân `u` và móc `ư`, hoặc `a` và trăng `ă`) tự hút nhau trước khi chia cho head CTC.
  - **Cô lập gradient CTC (hoặc warm-up bằng Attention/SGM CE trước)** giữ cho backbone `RepSVTREncoder` trích xuất biên nét dấu sắc/huyền/hỏi/ngã sắc nét thay vì bị nhòe bởi đường đi CTC mơ hồ.
- **Cách cài đặt cho Flash v7.0 (PyTorch/ONNX):**
  - **Thay hoặc bổ trợ `LocalDiacriticConv` bằng `LightSimilarityGCN` (`~0.13 MB INT8 ONNX`):**
    Trên chuỗi `seq` kích thước `[B, T, 256]` ($T = W/4 \le 128$):
    ```python
    # T <= 128 -> ma trận [B, T, T] cực nhẹ, 100% ops chuẩn ONNX (MatMul, Softmax/Sigmoid, Div)
    q = F.normalize(self.proj_q(seq), dim=-1)       # [B, T, 64]
    A_S = torch.bmm(q, q.transpose(1, 2))           # [-1, 1]
    # A_D tính động theo T: |i - j| <= window (hoặc mask khoảng cách học tham số beta)
    idx = torch.arange(T, device=seq.device, dtype=seq.dtype)
    A_D = torch.sigmoid(self.beta - torch.abs(idx[:, None] - idx[None, :]))
    agg = torch.bmm(A_S * A_D.unsqueeze(0), self.proj_v(seq))
    out = seq + self.scale * self.out_proj(agg)     # Zero-Init out_proj như v6.0!
    ```
  - **GTC-NRTR Training Branch (Training-only, 0 MB ONNX):** Thêm 1 Transformer Decoder 2 lớp (d_model=256, cross-entropy trên nhãn chuẩn) nối vào `feat_2d` trong lúc train trên Colab T4 (~thêm 15% thời gian epoch, vẫn gọn trong 25 phút). Áp dụng **Warm-up GTC**: 5 epoch đầu cho backbone học chủ yếu từ $\mathcal{L}_{NRTR} + \mathcal{L}_{2D\text{-}SGM} + \mathcal{L}_{tone}$ (giảm trọng số $\mathcal{L}_{ctc}$ xuống `0.1` như SVTRv2 hoặc `.detach()` 50% gradient CTC ở `encoder`), các epoch cuối fine-tune đầu cuối với $\mathcal{L}_{ctc}$ đầy đủ.
  - **Edit-Distance Pseudo-Label Filtering (PP-OCRv5):** Nếu dùng model teacher (hoặc ensemble nhiều checkpoint/augmentation TTA) gán nhãn cho ảnh thực tế chưa gán nhãn tiếng Việt, chỉ giữ mẫu có chuẩn hóa `1 - EditDist(pred_tta1, pred_tta2) >= 0.95` và **tất cả âm tiết đầu ra hợp lệ trong `am_tiet_vi.txt`**.

---

### Đột phá #3 — MGP-STR (`2209.03592`): Nhánh Dự Đoán Đa Mức Độ (Âm Tiết / Subword A3 Auxiliary Head)
- **Cơ chế & công thức cốt lõi:**
  - Dùng module **A3 (Adaptive Addressing and Aggregation)** tách thông tin từ feature map:
    $$y_i = A_i(Z) = \text{softmax}(\alpha_i(Z))^T (Z U)^T$$
    với $\alpha_i(\cdot)$ là `GroupConv 1x1`.
  - MGP-STR gắn song song 3 đầu ra ở 3 mức độ hạt: **Character** + **BPE** + **WordPiece** mà không cần LM rời, tối ưu đa nhiệm bằng tổng 3 Cross-Entropy loss.
- **Vì sao trị đúng lỗi dấu tiếng Việt:**
  - Tiếng Việt đơn âm tiết: mỗi từ cách nhau bởi dấu cách là một **âm tiết hoàn chỉnh** (~6.800 âm tiết chuẩn). Khi chỉ tối ưu mức ký tự đơn lẻ, model dễ nhận sai tổ hợp vô nghĩa kiểu `"tươì"` (nhầm vị trí dấu trên `u` vs `ơ`), `"qủa"` vs `"quả"`, `"hoà"` vs `"hòa"`, hoặc nhầm dấu hỏi/ngã trên những âm tiết ít gặp.
  - Nếu ép visual backbone đồng thời dự đoán ở **mức âm tiết (hoặc Base-Word + Tone-Pattern)** thông qua một **Auxiliary Syllable/Subword Head** (chỉ bật lúc train!), các biểu diễn tại `svtr_encoder` buộc phải mã hóa **sự kết hợp hợp lệ giữa phụ âm đầu + vần + dấu thanh** trong không gian thị giác.
- **Cách cài đặt cho Flash v7.0 (PyTorch/ONNX):**
  - Không dùng vocab BPE tiếng Anh 50k (quá nặng). Tạo **Vietnamese Syllable / Subword Auxiliary Head** gọn nhẹ (~2.000–3.000 âm tiết tiếng Việt phổ biến nhất phủ >98% corpus + `<unk>`/`<pad>`):
    - Lúc train: Dùng $T_{syl} = 16$ truy vấn A3 (`nn.Conv1d(256, 16, 1)` softmax trên `seq` tạo 16 slot âm tiết) $\to$ `Linear(256, 2500)` $\to$ `CE_Loss` (hoặc **CTC trên chuỗi ID âm tiết** cực gọn, thậm chí không cần A3 vì chuỗi GT đã phân tách sẵn âm tiết theo khoảng trắng!).
    - **Mẹo siêu nhẹ cho Flash v7.0:** Nếu dùng **Auxiliary Syllable-CTC Head** (`Linear(256, 2502)` trên `seq` `[T, B, 256]` tách theo khoảng trắng), ta ép thẳng chuỗi hidden state $W/4$ phải biết gom cụm cả âm tiết mang dấu! Khi xuất ONNX, **xóa bỏ hoàn toàn head này** $\to$ **0 MB ONNX overhead**, nhưng chất lượng đặc trưng dấu-vần trong backbone tăng rõ rệt.

---

### Đột phá #4 — ABINet (`2103.06495`): BCN (Chống Tự Nhìn Chính Mình) + Gated Fusion + Lặp Tinh Chỉnh + Ensemble Self-Training
- **Cơ chế & công thức cốt lõi:**
  1. **Bidirectional Cloze Network (BCN):** Transformer Decoder $L$ tầng **không có self-attention** (chỉ cross-attention vào vector xác suất đầu vào $K_i = V_i = P(y_i)W_l$) và áp dụng **Diagonal Mask** $M_{ii} = -\infty, M_{ij}=0\ (i\neq j)$:
     $$F_{mha} = \text{softmax}\left(\frac{QK^T}{\sqrt{C}} + M\right)V$$
     *Điểm mấu chốt:* Token ở vị trí $i$ **tuyệt đối không được nhìn thấy $P(y_i)$ ở bất kỳ tầng nào**, buộc phải suy luận hoàn toàn từ ngữ cảnh trái + phải!
  2. **Blocking Gradient Flow (BGF) & Gated Fusion:** Chặn gradient từ VM sang LM để LM học quy luật ngôn ngữ thực sự (không BGF làm giảm 0.9% accuracy). Kết hợp bằng cổng:
     $$G = \sigma([F_v, F_l]W_f), \quad F_f = G \odot F_v + (1-G) \odot F_l$$
  3. **Iterative Correction ($M=2$ hoặc $3$):** Đưa xác suất sau Fusion của vòng trước quay lại làm đầu vào BCN ở vòng sau để sửa dần hiệu ứng domino khi 2–3 chữ cạnh nhau cùng sai dấu.
  4. **Semi-Supervised Filtering:** Chỉ nhận pseudo-label cho ảnh không nhãn khi độ tự tin ký tự thấp nhất đạt ngưỡng:
     $$C = \min_{1\le t\le T} \exp(\mathbb{E}[\log P(y_t)])$$
- **Vì sao trị đúng lỗi dấu của ViToneFix-Tiny hiện tại:**
  - Nhìn thẳng vào [`ConvTransformerBlock`](file:///home/antigravity/tung116201013/sieu-ocr-v3-tron-bo/06-colab-training/flash_v6_0/vitonefix_tiny.py#L101-L124) của `ViToneFix-Tiny`: hiện đang dùng `DWConv1d k=5` + `DynamicSelfAttention` **KHÔNG có diagonal mask** trên `emb(ids)`. Khi dữ liệu train có 20% câu sạch và nhiều nguyên âm giữ nguyên dấu đúng, self-attention dễ học đường tắt "nhìn chính token $i$ rồi copy lại dấu đầu vào", làm yếu khả năng tự suy luận lại dấu cho những chữ mờ hoặc mất dấu!
  - Đồng thời, `ViToneFixTiny` chỉ nhận ID ký tự `argmax` (`[B, L]`), hoàn toàn vứt bỏ **độ phân vân (probability/entropy)** của Flash OCR!
- **Cách cài đặt cho ViToneFix v2 (PyTorch/ONNX):**
  1. **Nâng cấp kiến trúc `ViToneFix v2` (BCN-Hybrid, vẫn $\le 1.5\text{ MB INT8 ONNX}$):**
     - Giữ `DWConv1d k=5` cho nhánh *local visual/syllable context* hoặc **chỉ che vị trí hiện tại trong `DynamicSelfAttention`** bằng mask đường chéo động $M = -\infty \cdot I_L$ (`attn = attn.masked_fill(eye_mask, -1e4)`, rất dễ export ONNX: `eye = torch.eye(L, device=x.device).unsqueeze(0).unsqueeze(0) * -1e4`), hoặc tách rõ **Context Stream (BCN-style, không tự nhìn $i$)** và **Input Prior Stream ($F_v$)** rồi hòa trộn qua **Gated Fusion** $G = \sigma([F_v, F_l]W_f)$!
     - Áp dụng **Iterative Refinement $M=2$** ngay trong JS/WASM hoặc trong đồ thị PyTorch (với câu dài $L \le 128$, 1 pass của model 1.1M params chỉ mất $<2\text{ ms}$, chạy 2 pass vẫn $<4\text{ ms}$): Vòng 1 sửa các lỗi dấu rõ ràng $\to$ làm sạch ngữ cảnh $\to$ Vòng 2 sửa nốt chữ còn lại bị nhiễu chéo (ví dụ cụm 2 từ cạnh nhau cùng sai dấu `"ngươi viêt"` $\to$ `"người viêt"` $\to$ `"người viết"`).
  2. **Self-Training cho Flash v7.0:** Dùng công thức $C = \min_t P(y_t)$ (xác suất tối thiểu trên các frame non-blank của câu) để tự động khai thác hàng chục nghìn ảnh crop thực tế không nhãn mà không làm nhiễm độc dấu thanh.

---

### Đột phá #5 — PARSeq (`2207.06966`): Tinh Chỉnh Có Điều Kiện Thị Giác (Visual-Conditioned Refinement) & PLM Masking
- **Cơ chế & công thức cốt lõi:**
  - **Phát hiện quan trọng của PARSeq:** ABINet BCN dù rất mạnh nhưng khi đứng làm pure-text spell-checker (độc lập với ảnh $z$) chỉ đạt **41.9% word accuracy** khi tự sửa lỗi, vì **nó hay sửa nhầm từ đúng thành từ sai có tần suất ngôn ngữ cao hơn**!
  - PARSeq giải quyết bằng **Visio-Lingual Decoder**: vị trí $p$ đi qua (1) Context-Position Attention với permutation mask $m$ (`PLM`), sau đó đi qua (2) **Image-Position Cross-Attention** nhìn lại visual features $z$ trước khi ra quyết định!
- **Vì sao trị đúng điểm nghẽn lớn nhất của ViToneFix-Tiny:**
  - Hiện tại [`safe_apply_tonefix`](file:///home/antigravity/tung116201013/sieu-ocr-v3-tron-bo/06-colab-training/flash_v6_0/vitonefix_tiny.py#L151-L218) phải cài ngưỡng cứng cực cao `conf_thr=0.94` khi cả 2 từ đều có trong từ điển (ví dụ `"của"` vs `"cũa"`, `"mới"` vs `"mỡi"`, `"tôi"` vs `"tối"`), vì ViToneFix-Tiny **không biết Flash OCR tự tin hay đang phân vân** ở ký tự đó!
  - Nếu Flash OCR đọc `"mới"` với xác suất $P(\text{ớ})=0.51, P(\text{ờ})=0.48$, ViToneFix cần tự tin sửa theo ngữ cảnh; nhưng nếu Flash OCR đọc tên riêng `"Hòa"` với $P(\text{ò})=0.99$, ViToneFix **không bao giờ** được sửa thành `"Hóa"` dù từ ngữ cảnh hay đi với `"Hóa"`.
- **Cách cài đặt cho ViToneFix v2 (PyTorch/ONNX):**
  - **Truyền Confidence / Top-2 Margin từ Flash OCR vào ViToneFix v2 (không cần truyền toàn bộ image feature nặng nề!):**
    - Thay vì Flash OCR chỉ xuất chuỗi `argmax` sang ViToneFix, tại mỗi ký tự sau CTC collapse (gom các frame thuộc ký tự đó), Flash OCR đã có sẵn vector xác suất trong họ chữ cái `VI_FAMILIES` (ví dụ xác suất của gốc, sắc, huyền, hỏi, ngã, nặng + mũ/móc, hoặc **18–24 chiều soft-prob trong họ + entropy**!).
    - Đầu vào của `ViToneFix v2` gồm: `emb(ids)` + `Linear(soft_ocr_probs)` (hoặc `conf_scalar_feat` gồm `top1_prob, top2_prob, margin, is_ambiguous`), đóng vai trò là **nhánh Visual Evidence $F_v$** đưa vào **Gated Fusion** $G = \sigma([F_v, F_l]W_f)$ với nhánh ngôn ngữ BCN $F_l$!
    - *Chi phí:* Tăng gần như **0 KB** cho mô hình (chỉ thêm `Linear(6, 160)` $\approx 1\text{ KB}$!), tương thích 100% ONNX dynamic shape `[1, L]`, nhưng biến ViToneFix v2 từ *mù ảnh* thành **Visual-Confidence-Aware Post-OCR** đúng tinh thần PARSeq + ABINet!
  - **Huấn luyện bằng Permutation/Cloze Masking (PLM) kiểu PARSeq:** Thay vì chỉ drop ngẫu nhiên dấu, dùng mask hoán vị ngẫu nhiên trên attention mask của ViToneFix v2 để mô hình học giải quyết mọi kịch bản mất dấu (chỉ mất 1 dấu giữa câu, mất toàn bộ dấu nửa câu đầu, hoặc mất dấu toàn câu).

---

### Đột phá #6 — 2D-CTC (`1907.09705`): Định Tuyến Đường Đi Dọc 3 Dải Động (3-Strip Path Transition Weighting)
- **Cơ chế & công thức cốt lõi:**
  - 2D-CTC chứng minh việc sập chiều cao ảnh ($\tilde{H} \to 1$) gây mất thông tin không gian và kéo nhiễu nền vào ký tự, làm giảm 2.7%–5.4% độ chính xác so với giữ $\tilde{H}$ qua hai bản đồ: *Probability Distribution Map* $X^1$ và *Vertical Path Transition Map* $\hat{\Psi} \in \mathbb{R}^{(\tilde{W}-1)\times \tilde{H}}$.
- **Vì sao trị đúng lỗi dấu tiếng Việt & cách tinh gọn cho Flash v7.0:**
  - Cài đặt đầy đủ DP của 2D-CTC trên T4 và export sang ONNX/WASM quá nặng (tăng gấp $\tilde{H}$ lần chi phí softmax trên vocab 270 và phức tạp hóa decoder WASM).
  - Tuy nhiên, có thể trích xuất **tinh hoa nhẹ nhất của 2D-CTC** để nâng cấp trực tiếp [`ZoneAwareHeightPool`](file:///home/antigravity/tung116201013/sieu-ocr-v3-tron-bo/06-colab-training/flash_v6_0/model_v60.py#L33-L62) trong Flash v7.0:
    - Hiện tại `ZoneAwareHeightPool` ghép cứng `[top, mid, bot]` qua `Conv 1x1` tĩnh. Với chữ viết tay hoặc chữ nghiêng, ranh giới giữa vùng dấu và vùng thân chữ xê dịch theo từng cột $w$.
    - Thêm một nhánh **3-Strip Path Transition Attention** ($\Psi \in \mathbb{R}^{B \times 3 \times 1 \times W/4}$, sinh bởi `Conv2d(384, 3, kernel_size=(3,1))` $\to$ `Softmax(dim=2)` theo chiều cao 3 dải!) để tính thêm đặc trưng định tuyến động $z_{dyn} = \sum_{h=1}^3 \Psi_{:,h,:,:} \odot x_{:,h,:,:}$ ghép cùng nhánh concat 3 dải! Dung lượng tăng thêm **$< 5\text{ KB}$**, 100% ONNX native.

---

### Đột phá #7 — HAAP (`2405.09125`): Cross-modal Hierarchical Attention 1-Pass (CHA)
- **Cơ chế & công thức cốt lõi:**
  - Thay vì vòng lặp Iterative Refinement (IR) tốn gấp 2–3 lần thời gian suy luận như ABINet/PARSeq, HAAP dùng **CHA** 2 tầng nối tiếp trong cùng 1 forward pass:
    1. $\text{Attn}_{cv} = \text{Attn}_c + \text{MHA}(\text{Attn}_c, z_l)$ (cập nhật đặc trưng ngữ cảnh bằng bằng chứng thị giác $z_l$ trước),
    2. $\text{Attn}_{p} = p + \text{MHA}(p, \text{Attn}_{cv}, M)$, $\text{Attn}_f = \text{Attn}_p + \text{MHA}(\text{Attn}_p, z_l)$ (truy vấn vị trí đọc cả ngữ cảnh đã hiệu chỉnh lẫn ảnh).
- **Ý nghĩa cho ViToneFix v2:**
  - Nếu dùng `ViToneFix v2` dạng 2-stage (lớp 1 sửa dựa trên Visual Evidence + Cloze Context, lớp 2–3 nhận luôn *Updated Visual-Gated Probabilities* từ lớp 1 làm K/V mới cho BCN), ta thu được **hiệu ứng tương đương Iterative Correction ngay trong 1 lần chạy ONNX duy nhất** (không cần chạy model ONNX 2 lần từ phía JavaScript WASM!).

---

## 3. Lộ Trình Đề Xuất Cụ Thể Cho Flash v7.0 & ViToneFix v2 (Đạt Chuẩn $\le 15$ MB WASM & Train 20–30 Phút / 1x T4)

| Thành phần | Nâng cấp từ v6.0 $\to$ v7.0 / v2 | Nguồn bài báo | Chi phí ONNX INT8 | Dự kiến tác động lên lỗi dấu TV |
| :--- | :--- | :--- | :---: | :--- |
| **Flash v7.0 Backbone** | Thêm **Horizontal FRM** trên 3 strip trước `ZoneAwareHeightPool` + **3-Strip Path Transition $\Psi$** | `#13 SVTRv2`, `#22 2D-CTC` | `+0.35 MB` | Giảm mạnh lỗi dấu lệch cột khi chữ nghiêng / viết tay / chụp xiên |
| **Flash v7.0 Sequence** | Thay/bổ sung `LocalDiacriticConv` bằng **Light Similarity-Distance GCN** ($A_S \odot A_D$) | `#21 GTC` | `+0.13 MB` | Gom nét rời của `ư, ơ, đ, ă` và dấu thanh bị tách thành một ký tự chuẩn |
| **Flash v7.0 Training-Only** | **2D-SGM** trên `feat_2d` + **Auxiliary Syllable-CTC Head** (~2.5k âm tiết TV) + **GTC-NRTR Guidance** (giảm CTC grad vào encoder ở giai đoạn đầu) + **Aspect-Ratio Buckets** | `#13 SVTRv2`, `#18 MGP-STR`, `#19 PP-OCRv5`, `#21 GTC` | **`0 MB`** (cắt khi export!) | Ép encoder giữ chi tiết 2D vùng dấu + học ràng buộc vần–thanh điệu tiếng Việt |
| **Data / Self-Training** | Hard synthetic dấu thanh kiểu Pinyin + **Min-Char Confidence / Edit-Distance Pseudo-Labeling** ($C \ge 0.95$ + khớp `am_tiet_vi.txt`) | `#19 PP-OCRv5`, `#16 ABINet` | **`0 MB`** | Tăng độ phủ font mờ, nét đứt, chữ thực tế không bị nhiễm nhãn sai |
| **ViToneFix v2** | Chuyển self-attn sang **BCN Diagonal-Masked** ($M_{ii}=-\infty$) + nhận **OCR Confidence/Top-2 Margin** qua **Gated Fusion** + 2-step internal CHA/Refinement | `#16 ABINet`, `#17 PARSeq`, `#23 HAAP` | `+0.15 MB` ($\sim 1.2\text{ MB}$ tổng) | Không tự copy dấu sai của chính mình; không sửa bậy tên riêng/chữ đúng chắc chắn |

**Tổng dung lượng ước tính sau nâng cấp:** $\approx 9.56\text{ MB (Flash v7.0)} + 1.20\text{ MB (ViToneFix v2)} \approx \mathbf{10.76\text{ MB INT8 ONNX}}$ — vẫn dư $> 4\text{ MB}$ so với trần 15 MB và giữ nguyên tốc độ real-time trên browser WASM!
