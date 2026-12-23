"""
Siêu OCR v4 — Unified Master Model Architecture (`SuperOcrUnified`)

Gộp toàn bộ năng lực từ các model hiện có:
- Detector: det_v3 (PaddleOCR DBNet v3)
- Printed OCR: dzngo_w8 (INT8 KV-cache Transformer)
- Handwriting OCR: vudang_fp16 (FP16 Transformer)
- Reference Backbone: LCNetV3 / SVTR (từ 07-tham-khao/handwritten-ocr)
- Language Post-process: vi-distilled.json + am_tiet_vi.txt

Từ 1 định nghĩa Master duy nhất này, script `split_tiers.py` sẽ cắt/phân tách
thành 4 tier theo yêu cầu:
  1. flash     (siêu nhẹ, siêu nhanh, CTC)
  2. standard  (bình thường, cân bằng chữ in)
  3. pro       (full offline, chữ in + viết tay + beam search)
  4. pro_api   (pro + Confidence Router gọi AI Vision API bên ngoài)
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import json


@dataclass
class ComponentSpec:
    name: str
    path: str
    role: str
    precision: str
    size_mb: float


@dataclass
class TierSpec:
    id: str
    label: str
    description: str
    backbone_mode: str
    detector: str
    recognizers: List[str]
    beam_search: bool
    language_post_process: bool
    external_api: bool
    api_fallback_confidence: float
    target_size_mb: str
    training_notebook: Optional[str]


class SuperOcrUnified:
    """Master registry & blueprint gộp toàn bộ thành phần OCR hiện có."""

    VERSION = "4.0-unified-master"

    def __init__(self) -> None:
        self.components: Dict[str, ComponentSpec] = {
            "det_v3": ComponentSpec(
                name="det_v3",
                path="05-models/det_v3.onnx",
                role="text_detection",
                precision="FP32",
                size_mb=2.4,
            ),
            "dzngo_encoder_w8": ComponentSpec(
                name="dzngo_encoder_w8",
                path="05-models/encoder_w8.onnx",
                role="printed_encoder",
                precision="INT8",
                size_mb=28.0,
            ),
            "dzngo_decoder_init_w8": ComponentSpec(
                name="dzngo_decoder_init_w8",
                path="05-models/decoder_init_w8.onnx",
                role="printed_decoder_init",
                precision="INT8",
                size_mb=0.8,
            ),
            "dzngo_decoder_step_w8": ComponentSpec(
                name="dzngo_decoder_step_w8",
                path="05-models/decoder_step_w8.onnx",
                role="printed_decoder_step",
                precision="INT8",
                size_mb=9.7,
            ),
            "vudang_encoder_fp16": ComponentSpec(
                name="vudang_encoder_fp16",
                path="05-models/vudang_encoder_fp16.onnx",
                role="handwriting_encoder",
                precision="FP16",
                size_mb=55.0,
            ),
            "vudang_decoder_fp16": ComponentSpec(
                name="vudang_decoder_fp16",
                path="05-models/vudang_decoder_fp16.onnx",
                role="handwriting_decoder",
                precision="FP16",
                size_mb=20.0,
            ),
            "svtr_ref": ComponentSpec(
                name="svtr_ref",
                path="07-tham-khao/handwritten-ocr/nnet/svtrnet.py",
                role="reference_svtr_backbone",
                precision="PyTorch",
                size_mb=0.0,
            ),
            "lcnetv3_ref": ComponentSpec(
                name="lcnetv3_ref",
                path="07-tham-khao/handwritten-ocr/nnet/lcnetv3.py",
                role="reference_lcnetv3_backbone",
                precision="PyTorch",
                size_mb=0.0,
            ),
        }

    def export_master_manifest(self) -> Dict:
        total_mb = round(sum(c.size_mb for c in self.components.values()), 2)
        return {
            "version": self.VERSION,
            "total_onnx_size_mb": total_mb,
            "components": {k: asdict(v) for k, v in self.components.items()},
        }

    def derive_tier(self, tier_id: str) -> TierSpec:
        """Từ Master model phân tách ra cấu hình của từng tier cụ thể."""
        if tier_id == "flash":
            return TierSpec(
                id="flash",
                label="Flash",
                description="Bản rút gọn siêu nhanh, ưu tiên tốc độ & mobile/web (dùng CTC INT8 sau khi train).",
                backbone_mode="pruned_lcnetv3_or_crnn_ctc",
                detector="det_v3",
                recognizers=["dzngo_encoder_w8", "dzngo_decoder_init_w8", "dzngo_decoder_step_w8"],
                beam_search=False,
                language_post_process=True,
                external_api=False,
                api_fallback_confidence=0.0,
                target_size_mb="≤ 12 MB (sau khi train/quantize)",
                training_notebook="06-colab-training/train_flash_crnn.ipynb",
            )
        if tier_id == "standard":
            return TierSpec(
                id="standard",
                label="Bình thường",
                description="Bản cân bằng tốc độ & độ chính xác cho chữ in tiếng Việt.",
                backbone_mode="transformer_int8_kvcache",
                detector="det_v3",
                recognizers=["dzngo_encoder_w8", "dzngo_decoder_init_w8", "dzngo_decoder_step_w8"],
                beam_search=False,
                language_post_process=True,
                external_api=False,
                api_fallback_confidence=0.0,
                target_size_mb="~25–40 MB",
                training_notebook="06-colab-training/finetune_standard_pro.ipynb",
            )
        if tier_id == "pro":
            return TierSpec(
                id="pro",
                label="Pro",
                description="Bản đầy đủ 100% offline: kết hợp chữ in (dzngo) + chữ viết tay (vudang) + beam search.",
                backbone_mode="ensemble_printed_handwriting",
                detector="det_v3",
                recognizers=[
                    "dzngo_encoder_w8",
                    "dzngo_decoder_init_w8",
                    "dzngo_decoder_step_w8",
                    "vudang_encoder_fp16",
                    "vudang_decoder_fp16",
                ],
                beam_search=True,
                language_post_process=True,
                external_api=False,
                api_fallback_confidence=0.0,
                target_size_mb="~80–120 MB",
                training_notebook="06-colab-training/finetune_standard_pro.ipynb",
            )
        if tier_id == "pro_api":
            return TierSpec(
                id="pro_api",
                label="Pro + AI (API)",
                description="Bản Pro cục bộ + Confidence Router chỉ gửi vùng ảnh khó / công thức LaTeX sang API bên ngoài.",
                backbone_mode="ensemble_plus_vision_api",
                detector="det_v3",
                recognizers=[
                    "dzngo_encoder_w8",
                    "dzngo_decoder_init_w8",
                    "dzngo_decoder_step_w8",
                    "vudang_encoder_fp16",
                    "vudang_decoder_fp16",
                ],
                beam_search=True,
                language_post_process=True,
                external_api=True,
                api_fallback_confidence=0.78,
                target_size_mb="Cục bộ như Pro + API",
                training_notebook="06-colab-training/finetune_standard_pro.ipynb",
            )
        raise ValueError(f"Unknown tier_id: {tier_id}")


if __name__ == "__main__":
    master = SuperOcrUnified()
    print(json.dumps(master.export_master_manifest(), indent=2, ensure_ascii=False))
