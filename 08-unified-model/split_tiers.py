"""
Phân tách từ SuperOcrUnified (1 Master Model) thành 4 cấu hình tier:
- tiers/flash.json
- tiers/standard.json
- tiers/pro.json
- tiers/pro_api.json
"""

import json
import os
from dataclasses import asdict
from unified_ocr_arch import SuperOcrUnified

TIERS = ["flash", "standard", "pro", "pro_api"]


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "tiers")
    os.makedirs(out_dir, exist_ok=True)

    master = SuperOcrUnified()

    # 1. Xuất master manifest (đã gộp toàn bộ)
    master_path = os.path.join(base_dir, "master_manifest.json")
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master.export_master_manifest(), f, indent=2, ensure_ascii=False)
    print(f"Wrote master manifest -> {master_path}")

    # 2. Phân tách thành 4 tier
    for tier_id in TIERS:
        spec = master.derive_tier(tier_id)
        tier_path = os.path.join(out_dir, f"{tier_id}.json")
        payload = asdict(spec)
        payload["resolved_components"] = [
            asdict(master.components[name])
            for name in [spec.detector, *spec.recognizers]
            if name in master.components
        ]
        with open(tier_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        total_mb = round(sum(c["size_mb"] for c in payload["resolved_components"]), 2)
        print(f"Wrote tier [{tier_id}] ({total_mb} MB current) -> {tier_path}")


if __name__ == "__main__":
    main()
