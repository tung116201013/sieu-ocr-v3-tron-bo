# Báo cáo Nghiên cứu Batch 5 (Papers #49 – #60) cho Flash OCR v7.0 & ViToneFix v2

**Mục tiêu hệ thống đích:**
- **Visual OCR (`Flash OCR v7.0`):** Nâng cấp từ `FlashRepSVTRv6` (`RepSVTREncoder` + `ZoneAwareHeightPool` 3-strip + `2-layer SVTR` + `LocalDiacriticConv` DWConv 1×7 + CTC head, `9.08 MB` INT8 ONNX, input `H=48`, stride `W/4`, `T=W/4`, SGM + Aux Tone-Head + Tone-Weighted CTC).
- **Post-OCR (`ViToneFix v2`):** Nâng cấp từ `ViToneFix-Tiny` (`1.03 MB` INT8 ONNX, 3-layer Conv-Transformer, OOD-locked qua `am_tiet_vi.txt`).
- **Ràng buộc cứng:** Tổng dung lượng client-side browser WASM **≤ 15 MB INT8 ONNX**, huấn luyện trên **1× Colab T4 GPU trong ~20–30 phút**.

---

## 1. Bảng Tổng Hợp 12 Bài Báo (#49 – #60)

| STT | arXiv ID | Năm | Tên bài báo | Kỹ thuật lõi | Mức độ áp dụng |
| :-: | :--- | :-: | :--- | :--- | :---: |
| 49 | `2510.26521` | 2025 | *Hebrew Diacritics Restoration using Visual Representation (DiVRit)* | Xếp hạng ứng viên từ điển ở mức từ bằng zero-shot inner-product giữa context embedding và ảnh render ứng viên qua `PIXEL` (ViT-MAE 12+8 layers) + KNN candidate generator. | **THẤP** |
| 50 | `2201.06757` | 2022 | *Dilated Convolutional Neural Networks for Lightweight Diacritics Restoration* | **A-TCN** (1D dilated conv acausal `d=1,2,4,8`, `k=5`), **1D-as-2D Conv** tối ưu cho ONNX trình duyệt, **Partial Dediacritization Augmentation** (drop ngẫu nhiên 80% dấu), xuất ký tự trực tiếp để sửa cả lỗi cục bộ. | **CAO** |
| 51 | `2006.04016` | 2020 | *A Multitask Learning Approach for Diacritic Restoration* | Học đa nhiệm phân cấp (Hierarchical MTL): `DIAC` kết hợp `Word Segmentation` (IOB), `POS tagging`, `Syntactic Diacritization` qua cầu nối `CharToWord` & `WordToChar` (BiLSTM + fastText). | **TRUNG BÌNH** |
| 52 | `2105.11408` | 2021 | *Diacritics Restoration using BERT with Analysis on Czech language* | Token classification trên **Diacritization Instruction Set** (`idx:MARK`, `<KEEP>`); giảm **35% lỗi trên Tiếng Việt** (`97.73% → 98.53%`); phân tích 44% "lỗi" là biến thể đúng hoặc sửa gold sai chính tả. | **CAO** |
| 53 | `2211.00288` | 2022 | *Self-supervised Character-to-Character Distillation for Text Recognition (CCD)* | Tách vùng ký tự self-supervised (U-Net học từ K-means `K=2` + clustering) trên ảnh thường $X_{reg}$, chiếu qua ma trận biến đổi $\pi$ sang ảnh biến dạng $X_{irr}$, chưng cất EMA ở mức từng ký tự. | **TRUNG BÌNH - CAO** |
| 54 | `2507.06275` | 2025 | *Advancing Offline Handwritten Text Recognition: A Systematic Review of Data Augmentation and Generation Techniques* | Khảo sát PRISMA (1,302 → 55 bài) về Traditional Aug, GAN, Diffusion, Transformer sinh chữ viết tay. Không có công thức/module nhẹ mới. | **THẤP** |
| 55 | `2503.18746` | 2025 | *Linguistics-aware Masked Image Modeling for Self-supervised Scene Text Recognition (LMIM)* | Dual-branch MAE: nhánh che 75% ảnh $X$ + nhánh **Linguistic Guidance** dùng ảnh $\hat{X}$ *cùng nội dung text nhưng khác font/nền/nhiễu* để trích đặc trưng bất biến thị giác (cross-attention). | **TRUNG BÌNH - CAO** |
| 56 | `2108.06949` | 2021 | *Data Augmentation for Scene Text Recognition (STRAug)* | Thư viện **36 hàm augmentation chuyên cho STR** (8 nhóm: Warp TPS, Geometry, Noise, Blur, Weather, Camera, Pattern, Process) + RandAugment; phân tích tại sao CutOut/CutMix thông thường phá hủy nhãn STR. | **CAO** |
| 57 | `2012.14459` | 2020 | *Enhancing Handwritten Text Recognition with N-gram sequence decomposition and Multitask Learning* | **Hierarchical / Block Multi-task CTC** huấn luyện đồng thời Unigram + Bigram + Trigram/4-gram CTC losses; lúc inference **bỏ nhánh phụ** chỉ decode Unigram (**0 MB / 0 ms overhead**), giảm `2.52% WER` & `1.02% CER`. | **CAO** |
| 58 | `2508.11499` | 2025 | *Handwritten Text Recognition of Historical Manuscripts Using Transformer-Based Models* | Fine-tune `TrOCR_BASE` + 10 augmentations (Elastic, Affine, Perspective, **Re-Resize**) + Top-5 Sentence Voting Ensemble (lưu ý: character-level voting làm hỏng chữ). | **THẤP - TRUNG BÌNH** |
| 59 | `2108.11667` | 2021 | *StackMix and Blot Augmentations for Handwritten Text Recognition* | **StackMix**: dùng CTC softmax peaks cắt mảnh ký tự/cụm MWE từ ảnh thật rồi ghép theo corpus text thành câu mới; **Blots**: đường cong Bézier mô phỏng gạch xóa; bỏ stride=2 ở block đầu ResNet giữ chiều rộng. | **CAO** |
| 60 | `2407.18616` | 2024 | *MOoSE: Multi-Orientation Sharing Experts for Open-set Scene Text Recognition* | Dispatcher định tuyến theo aspect ratio $r=W/H$ (Short-H, Long-H, Vertical) vào các size template riêng với DSBN (chia sẻ Conv, tách BatchNorm) tránh kéo giãn làm méo nét. | **TRUNG BÌNH - THẤP** |

*(Ghi chú đánh giá trung thực: Các bài `#49` DiVRit, `#54` Survey PRISMA, `#58` TrOCR Ensemble, `#60` MOoSE bị đánh dấu THẤP/TRUNG BÌNH-THẤP do nặng hàng trăm MB hoặc thiết kế cho open-set/chữ dọc/handwriting cổ, không phù hợp chạy trực tiếp trong giới hạn 15 MB ONNX WASM và 20–30 phút T4, nhưng các ý tưởng phụ như `Re-Resize` hoặc `Aspect-Ratio Bucketing` vẫn được chọn lọc nếu nhẹ.)*

---

## 2. Phân Tích Chuyên Sâu Top 7 Đột Phá Áp Dụng Ngay Cho Flash v7.0 & ViToneFix v2

### Đột phá #1 — Paper #57 (`2012.14459`): Hierarchical Multi-Task N-gram / Vần-CTC (0 MB & 0 ms Inference Overhead)
* **Tác giả & Phương pháp gốc:** Tassopoulou, Retsinas & Maragos (2020). Thay vì chỉ tối ưu duy nhất CTC trên unigram (ký tự đơn lẻ), mô hình học đồng thời nhiều mức phân rã n-gram theo cửa sổ trượt (stride=1): Unigram, Bigram, Top-1000 Trigram, Top-1000 Fourgram. Các n-gram không nằm trong tập Top-K (hoặc ký tự đặc biệt) được thay bằng token CTC blank `-`.
  * Hai kiến trúc: **Block Multi-Task (BMT)** (chia nhánh song song từ shared encoder) và **Hierarchical Multi-Task (HMT)** (đặt các CTC head xen kẽ giữa các tầng sequential từ mịn đến thô).
  * Công thức loss:
    $$\mathcal{L}_{total} = \mathcal{L}_{CTC}^{(1\text{-gram})}(y_u, \hat{T}_1) + \lambda_2 \mathcal{L}_{CTC}^{(2\text{-gram})}(y_b, \hat{T}_2) + \lambda_3 \mathcal{L}_{CTC}^{(3\text{-gram})}(y_t, \hat{T}_3)$$
  * Khi suy luận (inference): **loại bỏ hoàn toàn các nhánh Bigram/Trigram**, chỉ dùng nhánh Unigram với greedy decoding → **giảm 2.52% WER và 1.02% CER** với **0 chi phí bộ nhớ/tốc độ**.
* **Tại sao giảm mạnh lỗi dấu tiếng Việt:**
  * Dấu thanh và dấu phụ tiếng Việt (`ă, â, ê, ô, ơ, ư`) không tồn tại độc lập mà gắn chặt với **cấu trúc vần/âm tiết** (ví dụ: `uyê`, `ươ`, `iê`, `oă`, `ênh`, `anh`, `iêng`).
  * CTC Unigram thuần túy chỉ nhìn từng frame $T=W/4$ độc lập nên hay nhầm `â/ă`, `ê/e`, hoặc đặt sai vị trí dấu (`hòa/hoà`, `úy/uý`) khi nét mảnh bị mờ.
  * Khi ép tầng giữa học **Bigram/Rime-CTC**, encoder bắt buộc phải gom đặc trưng cụm nguyên âm + dấu + phụ âm cuối thành một đơn vị ngữ nghĩa (Implicit Language Model ngay trong visual encoder).
* **Cách triển khai cho `Flash OCR v7.0` (PyTorch / ONNX):**
  * Tận dụng ngay kiến trúc **2-layer SVTR** của `FlashRepSVTRv6` theo kiểu **HMT**:
    * Sau **SVTR Layer 1** (`B, T, D`): rẽ nhánh `AuxRimeCTC` (hoặc `AuxBigramCTC`) dự đoán **Top-512 hoặc Top-1000 cụm vần/bigram tiếng Việt có dấu** (xây từ `am_tiet_vi.txt`, mọi cụm ngoài Top-K gán thành `<blank>`). Chú ý: nếu có **Aux Tone-Head** sẵn từ v6, có thể ghép song song hoặc đặt `AuxBigramCTC` sau `ZoneAwareHeightPool` / `SVTR Layer 1`.
    * Sau **SVTR Layer 2 + LocalDiacriticConv**: giữ nguyên `Unigram CTC Head` chính + `Aux Tone-Head`.
  * Loss huấn luyện: $\mathcal{L} = \mathcal{L}_{CTC}^{unigram} + \lambda_{tone}\mathcal{L}_{tone} + 0.3\,\mathcal{L}_{CTC}^{vi\text{-}ngram}$.
  * Export ONNX: chỉ trace phần `Unigram CTC Head` → dung lượng vẫn giữ nguyên **~9.08 MB INT8 ONNX**, tốc độ WASM không đổi, thời gian train T4 chỉ tăng ~5–8%.

---

### Đột phá #2 — Paper #50 (`2201.06757`): Kiến trúc A-TCN, Thủ thuật 1D-as-2D Conv trên ONNX & Partial Dediacritization Augmentation
* **Tác giả & Phương pháp gốc:** Csanády & Lukács (2022). Xây dựng bộ khôi phục dấu chạy **trực tiếp trên trình duyệt qua ONNX** với dung lượng nhỏ gọn bằng **Acausal Temporal Convolutional Network (A-TCN)**:
  * **Kiến trúc:** Embedding ký tự `d=50` → hoán vị sang `(B, 50, 1, L)` và upsample lên `C=250` bằng `1×1 Conv` (thực chất ghép/chiếu tuyến tính nhanh) → **4 Residual Blocks** với **dilation đối xứng (acausal)** tăng theo cấp số nhân `d = 1, 2, 4, 8`, mỗi block gồm `2` lớp `(DilatedConv k=5 → BatchNorm → ReLU → SpatialDropout 0.2)` + skip connection → head phân loại toàn bộ bảng chữ cái (giúp sửa luôn lỗi ký tự lân cận chứ không chỉ dấu).
  * **Bí quyết ONNX trình duyệt (`1D-as-2D Conv`):** Thay `Conv1d` bằng `Conv2d` trên tensor có chiều cao `H=1` (`shape: [B, C, 1, L]`, `kernel_size=(1, 5)`, `dilation=(1, d)`, `padding=(0, 2*d)`). Nhóm tác giả chứng minh tối ưu hơn hẳn giảm feature dim về 1 và tương thích tốt với các backend ONNX trên trình duyệt.
  * **Partial Dediacritization Augmentation:** Trong quá trình train tự giám sát, **chỉ xóa dấu với xác suất $p=0.8$ trên từng ký tự có dấu** thay vì xóa sạch 100% câu.
* **Tại sao giảm mạnh lỗi dấu tiếng Việt:**
  * Đầu ra của `Flash OCR` **không phải văn bản không dấu 100%**, mà là văn bản **đúng ~90–95% dấu, chỉ sai/mất cục bộ ~5–10% chữ** (ví dụ: `"Chúc mừng năm mơi"` hoặc `"giải quyêt vân đề"`). Nếu ViToneFix chỉ train trên text mất hết dấu, nó sẽ bỏ qua tín hiệu thị giác cực kỳ quý giá từ các dấu *đã nhận dạng đúng* xung quanh!
  * Receptive field của A-TCN (`4 blocks × 2 layers, k=5, d=[1,2,4,8]`) đạt $1 + 2 \times 2 \times (5-1) \times (1+2+4+8) = 241$ ký tự (~45–50 từ tiếng Việt) hoàn toàn bằng **Conv thuần túy** — chạy nhanh gấp nhiều lần Transformer attention trên WASM CPU với chuỗi dài, và lượng tử hóa INT8 cực kỳ thân thiện.
* **Cách triển khai cho `ViToneFix v2` (PyTorch / ONNX):**
  1. **Kiến trúc Hybrid A-TCN + 1-layer Lightweight Self-Attention (hoặc Pure A-TCN):**
     * Giảm `channels` từ 250 xuống `96` hoặc `128` (vì vocab tiếng Việt ~200 ký tự nhưng chỉ cần ~1 MB INT8 ONNX → `4 blocks × 2 × DW-Separable Conv2d(1, 5)` chỉ tốn **~0.35–0.7 MB INT8 ONNX**!).
     * Triển khai tất cả Conv theo chuẩn **2D với `H=1`**: `nn.Conv2d(C, C, kernel_size=(1, 5), padding=(0, 2*d), dilation=(1, d))` để export ONNX chạy mượt trên WASM/WebGL.
  2. **OCR-Realistic Partial Corruption Augmentation:**
     * Không chỉ drop 80% dấu; dùng hỗn hợp tỷ lệ drop $p \sim \text{Uniform}(0.15, 0.85)$ + **Confusion Matrix Noise** lấy trực tiếp từ lỗi thực tế của Flash OCR v6 (ví dụ: hoán đổi `hỏi ↔ ngã` xác suất 35%, `sắc ↔ không dấu` 25%, `ă ↔ â ↔ a` 20%, `ư ↔ u`, `ơ ↔ o`).

---

### Đột phá #3 — Paper #52 (`2105.11408`): Diacritization Instruction Set & Vietnamese Error-Correction Distillation
* **Tác giả & Phương pháp gốc:** Náplava, Straka & Straková (2021). Thay vì để mô hình sinh chuỗi hoặc phân loại toàn bộ bảng chữ cái đích, mô hình dự đoán một **Instruction Set** cho từng token/âm tiết dạng `char_idx:DIACRITIC_MARK` (hoặc `<KEEP>`). Nếu mô hình lỡ chọn một instruction không hợp lệ về mặt hình thái (impossible instruction, vd thêm dấu hỏi vào phụ âm `t`), lệnh bị bỏ qua và ký tự giữ nguyên `<KEEP>`.
  * **Kết quả ấn tượng nhất là trên Tiếng Việt:** Với tập 2,018 instructions, alpha-word accuracy đạt **98.53% ± 0.037%** (so với 97.73% của BiLSTM+LM trước đó → **giảm 35% lỗi tương đối**!).
  * **Phát hiện quan trọng về dữ liệu:** Khi kiểm tra thủ công lỗi, **44% "lỗi"** thực chất không phải lỗi mô hình: **19%** là biến thể đều đúng ngữ cảnh (như *hòa/hoà*, *quý/quí*), và **25%** là do mô hình tự sửa đúng lại các từ bị viết sai dấu sẵn trong tập ground-truth web!
* **Tại sao giảm mạnh lỗi dấu tiếng Việt:**
  * Hiện tại `ViToneFix-Tiny` dự đoán ký tự đích, vẫn có rủi ro (dù có OOD lock) làm thay đổi nhầm ký tự gốc hoặc chi phí softmax cao trên toàn bộ ~190 ký tự tiếng Việt.
  * Nếu chuyển đầu ra của `ViToneFix v2` thành **Factored Syllable/Vowel Diacritic Instruction** trên âm tiết (hoặc từng nguyên âm hạt nhân): mỗi âm tiết chỉ dự đoán **(1) Tone Instruction** (6 lớp: `ngang, huyền, sắc, hỏi, ngã, nặng` + `<KEEP>`) và **(2) Vowel-Mod Instruction** (các biến đổi `a↔ă↔â`, `e↔ê`, `o↔ô↔ơ`, `u↔ư`, `d↔đ` + `<KEEP>`).
  * Điều này **khóa cứng khung phụ âm đầu và vần cuối**, giảm không gian nhãn xuống chỉ còn ~15–20 lớp thay vì ~190 lớp, triệt tiêu lỗi "bịa chữ" và ép mô hình tập trung 100% dung lượng 1 MB vào quyết định dấu thanh/mũ/móc!
* **Cách triển khai cho `ViToneFix v2` & Làm sạch Dataset:**
  1. **Factored Instruction Head:** Trong `ViToneFix v2`, tại mỗi vị trí ký tự (hoặc token âm tiết), đầu ra là 2 head siêu nhẹ: `head_tone` (7 lớp: `KEEP` + 6 thanh) và `head_mod` (7 lớp: `KEEP`, `breve_ă`, `circumflex_âêô`, `horn_ơư`, `stroke_đ`, `plain`). Kết hợp kiểm tra hợp lệ với `am_tiet_vi.txt` (nếu instruction tạo âm tiết không thuộc `am_tiet_vi.txt` → tự động fallback sang top-2 hợp lệ hoặc `<KEEP>`).
  2. **Teacher Distillation & Data Cleaning trên Colab:** Dùng một BERT/PhoBERT fine-tuned theo cơ chế Instruction Set của Náplava et al. chạy offline làm sạch tập train (loại bỏ/sửa ~25% câu web gõ sai dấu), và xuất **soft-targets / hard pseudo-labels** để train `ViToneFix v2` trong < 15 phút trên T4.

---

### Đột phá #4 — Paper #56 (`2108.06949`): STRAug (36 Hàm Augmentation cho STR) & Quy tắc An Toàn cho Dấu
* **Tác giả & Phương pháp gốc:** Rowel Atienza (2021). Thiết kế 36 phép biến đổi ảnh chia làm 8 nhóm (*Warp, Geometry, Noise, Blur, Weather, Camera, Pattern, Process*) dưới API thống nhất `op(img, mag, prob)` dùng với **RandAugment** (tăng +0.89% đến +2.10% accuracy trên 6 kiến trúc OCR, riêng `Rosetta` +2.10%, `CRNN` +1.30%).
  * Công thức **TPS Warp (8 control points)** cho `Curve`, `Distort`, `Stretch` giúp mô phỏng chính xác chữ cong trên nhãn chai/giấy quăn, co giãn phi tuyến và biến dạng ống kính mà không cần mạng augmentation 1.5M tham số như *Learn to Augment*.
  * Chỉ ra thực nghiệm: **CutOut, CutMix, MixUp thông thường làm hại STR** vì xóa/trộn cục bộ làm mất hẳn một ký tự trong khi chuỗi nhãn vẫn giữ nguyên.
* **Tại sao giảm mạnh lỗi dấu tiếng Việt:**
  * Dấu thanh tiếng Việt (`sắc/huyền/hỏi/ngã/nặng`) kích thước chỉ khoảng `3×3` đến `6×6` pixels ở dải trên/dưới (`top/bottom strip` của `H=48`). Các lỗi mất dấu ngoài thực tế đến từ **Motion/Gaussian Blur, Camera Pixelation/Low-Res, Shadow/Uneven Light, Perspective/Curve** — những thứ bộ synthetic text chuẩn thiếu hụt.
  * Ngược lại, nếu dùng `Pattern` (VGrid/HGrid) hoặc `CutOut` mù quáng lên dải trên/dưới của ảnh tiếng Việt, ta vô tình che đúng dấu `´` hoặc `?` khiến nhãn thành "nhiễu độc" (poisoned label: ảnh mất dấu hoàn toàn nhưng ground-truth vẫn ép model đoán có dấu → gây ảo giác dấu!).
* **Cách triển khai cho `Flash OCR v7.0`:**
  * Tích hợp trực tiếp gói `straug` vào PyTorch `Dataset.__getitem__` (chạy CPU đa luồng, 0 GPU overhead) với **RandAugment chọn `N=2` nhóm ngẫu nhiên mỗi ảnh, `mag ∈ {0, 1}`** (tránh `mag=2` quá gắt làm mất nét dấu ở `H=48`):
    * **Ưu tiên cao cho dấu:** `Blur` (Gaussian/Defocus/Motion), `Camera` (Pixelate, JPEG compression, Contrast/Brightness), `Geometry` (Perspective, Rotate nhỏ ±5°, Shrink), `Warp` (Distort, Stretch mức nhẹ `k ≤ 0.15`), `Weather` (Shadow/Fog nhẹ).
    * **Cảnh báo sửa đổi:** Với nhóm `Pattern` / `Grid` / `Blots` (#59), giới hạn độ mờ (alpha ≤ 0.4) hoặc tránh che đè hoàn toàn vào vùng top 25% và bottom 20% của chiều cao chữ.
  * Kết hợp thêm phép **`Re-Resize`** từ **Paper #58 (`2508.11499`)**: downscale xuống `H ∈ [18, 28]` (bilinear/nearest) rồi upscale lại `H=48` để mô phỏng chuẩn xác hiện tượng răng cưa/nhòe nét dấu trên ảnh chụp màn hình hoặc PDF nén thấp!

---

### Đột phá #5 — Paper #59 (`2108.11667`): Vietnamese StackMix (Ghép mảnh ảnh thật từ CTC Softmax Peaks)
* **Tác giả & Phương pháp gốc:** Shonenkov et al. (2021). Giải quyết bài toán thiếu dữ liệu thực đa dạng bằng **StackMix**:
  1. Lấy một model CTC đã train trước, chạy forward trên ảnh thật để lấy phân bố xác suất Softmax theo chiều rộng $T$.
  2. Thực hiện **Weakly-Supervised Symbol Segmentation**: tìm ranh giới từng ký tự/cụm ký tự từ các đỉnh Softmax (không cần bounding box thủ công!).
  3. Dùng `MWETokenizer` trên một **text corpus ngoài** để chọn các cụm từ dài `3..8` ký tự (tỷ lệ xác suất `[0.05, 0.15, 0.2, 0.2, 0.2, 0.2]`), tìm các mảnh ảnh thật khớp với từng cụm và **ghép nối ngang (stack)** thành dòng ảnh huấn luyện mới.
  4. Ngoài ra tác giả lưu ý: bỏ `stride=2` ở tầng đầu ResNet để tăng độ rộng feature map giúp các ký tự hẹp không bị gộp mất.
* **Tại sao giảm mạnh lỗi dấu tiếng Việt:**
  * Dữ liệu thật tiếng Việt thường bị lệch phân bố nặng: các dấu hiếm như **ngã (`~`), hỏi (`?`), hoặc tổ hợp hiếm (`uỷ, ưỡ, oă, khuy, nghuệch`)** xuất hiện rất ít trong ảnh thật so với synthetic text, dẫn đến domain gap khi gặp ảnh thật.
  * `StackMix` giúp tái tổ hợp **100% nét mực, nền giấy, ánh sáng và độ nhòe thật** từ tập ảnh thật ít ỏi thành hàng trăm nghìn dòng ảnh mới khớp đúng phân bố từ vựng/dấu hiếm trong `am_tiet_vi.txt` hoặc báo chí tiếng Việt — khắc phục triệt để nhược điểm của CutMix/MixUp mà **không cần tốn công gán nhãn lại**.
* **Cách triển khai cho `Flash OCR v7.0`:**
  * **Bước 1 (Offline 5 phút trên T4):** Dùng chính `Flash OCR v6.0` (đã đạt độ chính xác cao, stride `W/4`) chạy inference trên tập ảnh thật có nhãn để trích **CTC Viterbi / greedy peak boundaries** tách ra ngân hàng mảnh ảnh thật theo **âm tiết tiếng Việt** (tách theo khoảng trắng/CTC peak của dấu cách + cụm n-gram) — tách theo **cả âm tiết** giúp bảo toàn trọn vẹn dấu thanh phía trên/dưới nguyên âm, không cắt phạm vào dấu!
  * **Bước 2 (Online/Offline Mixing):** Khi train `Flash v7.0`, lấy text từ corpus tiếng Việt giàu dấu hiếm (hoặc danh sách `am_tiet_vi.txt` ghép ngẫu nhiên thành cụm 3–6 từ), bốc ngẫu nhiên các mảnh ảnh âm tiết thật tương ứng và ghép ngang (với blend nhẹ ở viền 2–3px hoặc giữ nguyên như bài báo chứng minh hiệu quả) để tạo batch dữ liệu bán-thực (semi-real).

---

### Đột phá #6 — Paper #55 (`2503.18746`): Cross-Appearance Linguistic Feature Alignment (Lấy cảm hứng từ LMIM)
* **Tác giả & Phương pháp gốc:** Zhang et al. (2025). Để giải quyết việc Masked Image Modeling (MAE) chỉ học tái tạo pixel cục bộ mà thiếu tri thức ngôn ngữ toàn cục, LMIM dùng 2 nhánh chung trọng số encoder: nhánh ảnh bị che $X$ và nhánh **Linguistic Guidance** nhận ảnh $\hat{X}$ có **cùng nội dung text nhưng khác hoàn toàn font chữ, màu sắc, nền và biến dạng**. Một module **Linguistics Alignment** trích xuất đặc trưng bất biến thị giác (vision-independent) từ $\hat{X}$ để dẫn hướng bộ giải mã tái tạo $X$, tối ưu $\mathcal{L} = \mathcal{L}_{recon} + \mathcal{L}_{align}$.
* **Tại sao giảm mạnh lỗi dấu tiếng Việt:**
  * Khi một ảnh bị mờ nhòe hoặc chói sáng làm dấu `~` trông gần giống `-` hay `?`, đặc trưng thị giác thuần túy bị sụp đổ. Nếu encoder của `Flash OCR` học được không gian đặc trưng **bất biến với font/nhiễu (degradation-invariant)** và đồng nhất giữa ảnh nhiễu $X$ với ảnh sạch chuẩn $\hat{X}$ có cùng chuỗi ký tự, nhánh CTC và SVTR sẽ tự động neo về biểu diễn của ký tự có dấu chuẩn thay vì trôi sang ký tự không dấu.
* **Cách triển khai gọn cho `Flash OCR v7.0` (Phù hợp 1× T4 20–30 phút, 0 MB ONNX):**
  * Không cần pretrain MAE 11M ảnh như bản gốc! Tích hợp ngay dạng **Dual-View Supervised Feature Alignment** trong vòng lặp train có nhãn:
    * Với mỗi mẫu synthetic/real $(X, y)$ trong batch, tạo (hoặc lấy) một ảnh sạch chuẩn $\hat{X}$ có **cùng nhãn $y$** nhưng font chuẩn/nền sạch (hoặc bản clean trước khi chạy STRAug).
    * Đưa cả $X$ (qua STRAug mạnh) và $\hat{X}$ (clean, stop-gradient như teacher hoặc EMA encoder) qua `RepSVTREncoder + ZoneAwareHeightPool + 2-layer SVTR` thu được $Z, \hat{Z} \in \mathbb{R}^{B \times T \times D}$.
    * Thêm **Cosine / L2 Feature Alignment Loss** giữa $Z$ và $\text{sg}(\hat{Z})$ (hoặc MSE trên lớp logits/hidden của `Aux Tone-Head`):
      $$\mathcal{L}_{align} = \frac{1}{BT} \sum_{b,t} \left(1 - \cos(Z_{b,t}, \text{sg}(\hat{Z}_{b,t}))\right)$$
    * Lưu ý: để $Z$ và $\hat{Z}$ khớp vị trí theo trục ngang $T=W/4$, ảnh $X$ chỉ áp dụng photometric/blur/resolution/slight-elastic aug (không dịch chuyển tọa độ ngang lớn so với $\hat{X}$). Lúc export ONNX, **vứt bỏ hoàn toàn nhánh $\hat{X}$** → **0 MB tăng thêm**.

---

### Đột phá #7 — Paper #53 (`2211.00288`): Transform-Aligned Character-to-Character Distillation (CCD)
* **Tác giả & Phương pháp gốc:** Guan et al. (2022). Khắc phục điểm yếu của SeqCLR (cắt feature theo lát dọc cố định nên hỏng khi gặp biến dạng hình học mạnh). CCD dùng một U-Net segmentation head tự giám sát (học từ pseudo-mask `K-means K=2` tách chữ/nền + clustering) để khoanh vùng từng ký tự $S_{reg}$ trên ảnh gốc, sau đó dùng chính **ma trận biến đổi hình học $\pi_{reg \to irr}$** ánh xạ vùng đó sang ảnh biến dạng $S_{irr} = \pi(S_{reg})$. Mean-pool feature theo đúng vùng $S_{reg}$ và $S_{irr}$ để chưng cất EMA Student-Teacher ở cấp từng ký tự.
* **Tại sao giảm mạnh lỗi dấu tiếng Việt:**
  * `FlashRepSVTRv6` sử dụng `ZoneAwareHeightPool` (3-strip theo chiều cao) và `T=W/4`. Khi chữ bị nghiêng (shear/rotate/perspective), phần dấu trên top-strip có thể **dịch ngang sang cột $t+1$ hoặc $t-1$** so với thân chữ ở middle-strip!
  * Nếu giữ tính nhất quán theo cột cố định $t$, dấu bị gán lệch sang ký tự kế bên. Áp dụng ý tưởng ánh xạ tọa độ theo ma trận $\pi$ của CCD giúp ép đặc trưng từng ký tự + dấu đi kèm trên ảnh bị nghiêng/cong vẫn khớp với đặc trưng của chính ký tự đó trên ảnh thẳng.
* **Cách triển khai cho `Flash OCR v7.0`:**
  * Khi áp dụng phép biến đổi hình học `Affine / Perspective / Curve` biết trước ma trận $\pi$ lên ảnh gốc $X_{reg} \to X_{irr}$ trong lúc train, không cần train hẳn U-Net + ViT nặng như bài báo: ta dùng trực tiếp **CTC-forced alignment / soft peak positions** trên ảnh $X_{reg}$ để xác định tâm hoành độ $x_k$ của mỗi ký tự, chiếu qua $\pi$ để tìm vị trí tương ứng $\tilde{x}_k$ trên $X_{irr}$ và tính **Character-Aligned Distillation Loss** giữa $F_{student}(X_{irr})[\tilde{x}_k]$ và $\text{sg}(F_{teacher}(X_{reg})[x_k])$. Tốn thêm ~10% thời gian train trên T4 và **0 MB** khi chạy ONNX.

---

## 3. Tóm Tắt Lộ Trình Khuyến Nghị (Tối Ưu Cho Budget ≤ 15 MB & 1× T4 30 Phút)

1. **Cho `Flash OCR v7.0` (giữ ~9.1 MB INT8 ONNX):**
   * **(Ưu tiên 1 — #57):** Thêm **Aux Vietnamese N-gram/Vần CTC Head** (Top-512 hoặc Top-1000 vần/bigram tiếng Việt) đặt sau SVTR Layer 1 theo kiểu HMT-CTC, vứt bỏ khi export ONNX (**0 MB overhead**).
   * **(Ưu tiên 2 — #56 & #58):** Áp dụng **STRAug (Blur, Camera/Pixelate, Perspective, TPS Curve/Distort nhẹ) + `Re-Resize`** trong RandAugment `N=2`, **cấm CutOut/Pattern che vùng top-25% / bottom-20%** để bảo toàn dấu.
   * **(Ưu tiên 3 — #59 & #55):** Dùng **Syllable StackMix** (cắt mảnh âm tiết ảnh thật bằng CTC peaks của v6, ghép theo văn bản nhiều dấu `? / ~ / ă / ơ / ư`) + **Dual-View Clean-vs-Degraded Feature Alignment** (`Cosine loss` giữa $Z_{degraded}$ và $\text{sg}(Z_{clean})$).

2. **Cho `ViToneFix v2` (mục tiêu ≤ 1.0–1.5 MB INT8 ONNX):**
   * **(Ưu tiên 1 — #50):** Thay/nâng cấp encoder bằng **Acausal TCN (`1D-as-2D Conv2d(1, 5)`, `dilation=1,2,4,8`)** kết hợp **Partial Dediacritization + OCR Confusion Augmentation** (giữ lại 15%–85% dấu đúng, chỉ làm nhiễu phần còn lại theo ma trận nhầm lẫn của Flash OCR).
   * **(Ưu tiên 2 — #52):** Chuyển head dự đoán sang **Factored Diacritic Instruction (`head_tone` 7 lớp + `head_vowel_mod` 7 lớp + `<KEEP>`)** khóa chặt cấu trúc phụ âm và kiểm tra OOD với `am_tiet_vi.txt`; kết hợp **lọc dữ liệu nhiễu / Teacher Distillation** từ PhoBERT offline.
