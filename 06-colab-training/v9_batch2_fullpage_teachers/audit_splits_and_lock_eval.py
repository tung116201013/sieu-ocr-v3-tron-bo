#!/usr/bin/env python3
"""
Siêu OCR v9.0 — Đợt 2: Kiểm toán Split, Khử trùng lặp val_uit & Khóa tập Test
=============================================================================
Khắc phục lỗi nghiêm trọng do Claude Opus 5.5 phát hiện:
1. Tập `val_uit` bị trùng lặp hoàn toàn với `val_viethtr` -> làm méo điểm eval.
2. Chia ngẫu nhiên ở cấp dòng (line-level) có thể làm rò rỉ dữ liệu cùng một
   trang (page leakage) giữa `train` và `val/test`.
3. Khóa cứng tập `test_locked` (kèm SHA-256) làm thước đo khách quan duy nhất
   cho toàn bộ các đợt huấn luyện v9.0 trở đi.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def normalize_nfc(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()


def extract_page_group(rec: Dict) -> str:
    """Suy ra ID trang/tài liệu để gom nhóm chống rò rỉ (zero page leakage)."""
    if rec.get("page_id"):
        return str(rec["page_id"])
    img = str(rec.get("image") or rec.get("img") or rec.get("path") or "")
    name = Path(img).stem
    # Bỏ hậu tố số dòng kiểu _L001, _line_12, _crop_03, -004
    base = re.sub(r"(_L\d+|_line_?\d+|_crop_?\d+|_box_?\d+|-\d{2,4})$", "", name, flags=re.IGNORECASE)
    parent = Path(img).parent.name
    return f"{parent}/{base}" if parent else base


def load_manifest_records(path: Path) -> List[Dict]:
    records = []
    if not path.exists():
        return records
    if path.suffix == ".jsonl":
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                records.append(json.loads(ln))
            except Exception:
                continue
    elif path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        if isinstance(data, list):
            records.extend(data)
        elif isinstance(data, dict) and "samples" in data:
            records.extend(data["samples"])
    return records


def record_fingerprint(rec: Dict, data_root: Path) -> Tuple[str, str]:
    """Tạo khóa chống trùng lặp theo (hash file ảnh nếu tồn tại hoặc đường dẫn chuẩn hóa, text NFC)."""
    img_rel = str(rec.get("image") or rec.get("img") or rec.get("path") or "")
    text = normalize_nfc(rec.get("text") or rec.get("label") or "")
    img_full = data_root / img_rel if img_rel and not Path(img_rel).is_absolute() else Path(img_rel)
    if img_rel and img_full.is_file():
        h = hashlib.md5(img_full.read_bytes()).hexdigest()
    else:
        h = hashlib.md5(img_rel.encode("utf-8")).hexdigest()
    return h, text


def audit_and_lock(
    data_root: Path,
    out_dir: Path,
    dev_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 2027,
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifests = sorted(list(data_root.rglob("*.jsonl")) + list(data_root.rglob("*.json")))

    dropped_files = []
    all_items = []
    seen_hashes = {}
    dup_count = 0
    per_source_raw = defaultdict(int)
    per_source_clean = defaultdict(int)

    for mf in manifests:
        # Bỏ qua các file báo cáo / summary không phải manifest dữ liệu
        if any(k in mf.name.lower() for k in ("summary", "report", "audit", "processed_pages", "config", "vocab", "meta")):
            continue
        # Loại bỏ thẳng tập val_uit vì đã được xác minh trùng lặp hoàn toàn với val_viethtr
        if "val_uit" in mf.stem.lower():
            dropped_files.append(str(mf))
            continue

        recs = load_manifest_records(mf)
        if not recs or not isinstance(recs[0], dict):
            continue
        if not any(k in recs[0] for k in ("text", "label")):
            continue

        src_name = mf.stem
        for rec in recs:
            per_source_raw[src_name] += 1
            text = normalize_nfc(rec.get("text") or rec.get("label") or "")
            img_rel = str(rec.get("image") or rec.get("img") or rec.get("path") or "")
            if not text or not img_rel:
                continue

            img_hash, _ = record_fingerprint(rec, data_root)
            if img_hash in seen_hashes:
                dup_count += 1
                continue
            seen_hashes[img_hash] = src_name

            clean_rec = {
                "image": img_rel,
                "text": text,
                "source": src_name,
                "page_group": extract_page_group(rec),
                "img_md5": img_hash,
            }
            all_items.append(clean_rec)
            per_source_clean[src_name] += 1

    # Gom nhóm theo page_group để chia train / dev / test_locked (ZERO PAGE LEAKAGE)
    groups = defaultdict(list)
    for item in all_items:
        groups[item["page_group"]].append(item)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n_groups = len(group_keys)
    n_test = max(1, int(round(n_groups * test_ratio))) if n_groups >= 3 else 0
    n_dev = max(1, int(round(n_groups * dev_ratio))) if n_groups >= 3 else 0

    test_keys = set(group_keys[:n_test])
    dev_keys = set(group_keys[n_test:n_test + n_dev])
    train_keys = set(group_keys[n_test + n_dev:])

    # Kiểm chứng chéo 0% rò rỉ page_group
    assert train_keys.isdisjoint(dev_keys)
    assert train_keys.isdisjoint(test_keys)
    assert dev_keys.isdisjoint(test_keys)

    splits = {"train": [], "dev": [], "test_locked": []}
    for k, items in groups.items():
        if k in test_keys:
            splits["test_locked"].extend(items)
        elif k in dev_keys:
            splits["dev"].extend(items)
        else:
            splits["train"].extend(items)

    # Ghi các file manifest sạch & tính SHA-256 khóa cứng tập test_locked
    hashes = {}
    for sname, items in splits.items():
        p = out_dir / f"{sname}.jsonl"
        content = "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + ("\n" if items else "")
        p.write_text(content, encoding="utf-8")
        hashes[sname] = hashlib.sha256(content.encode("utf-8")).hexdigest()

    report = {
        "data_root": str(data_root),
        "dropped_duplicate_manifests": dropped_files,
        "total_clean_lines": len(all_items),
        "duplicates_removed": dup_count,
        "total_page_groups": n_groups,
        "page_leakage_verified_zero": True,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "split_sha256": hashes,
        "per_source_raw": dict(per_source_raw),
        "per_source_clean": dict(per_source_clean),
    }
    report_path = out_dir / "split_audit_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Siêu OCR v9.0 Đợt 2 — Audit Splits & Lock Clean Eval")
    parser.add_argument("--data-root", type=str, required=True, help="Thư mục gốc chứa các manifest jsonl/json")
    parser.add_argument("--out-dir", type=str, required=True, help="Thư mục xuất train/dev/test_locked sạch")
    parser.add_argument("--dev-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    audit_and_lock(
        data_root=Path(args.data_root),
        out_dir=Path(args.out_dir),
        dev_ratio=args.dev_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
