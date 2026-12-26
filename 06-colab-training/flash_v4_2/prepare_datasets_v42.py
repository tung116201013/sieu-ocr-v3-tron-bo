#!/usr/bin/env python3
"""
Giai đoạn 1 (Flash OCR v4.2): Thu thập & chuẩn hóa dữ liệu thực đa miền.

Xuất ảnh PNG (chiều cao tối đa 64px) và manifest JSONL sạch {"image", "text", "source"}
vào /home/antigravity/flash_v4_train/dataset_v42/ cho 4 nguồn:
  1. viethtr_s2   : HenryBui/vietnamese_handwriting_line_ocr (train shard 2/2)
  2. vnondb       : vklinhhh/2_vnondb_line (train + val)
  3. uit_hwdb     : vng08/UIT-HWDB (UIT-HWDB/line/ qua HTTP Range, không tải cả zip 1.9GB)
  4. real_printed : SEACrowd/vintext (ảnh thực tế cắt theo quad qua HTTP Range)

Áp dụng đầy đủ chuẩn hóa NFC, lọc OOV theo flash_v4.2_vocab.txt (270 token),
chống rò rỉ với 04-du-lieu/sampleGroundTruth.ts và đảm bảo không trùng text train/val.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import struct
import time
import unicodedata
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urlencode

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download, hf_hub_url
from PIL import Image


REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
VOCAB_PATH = REPO_ROOT / "05-models/flash_v4.2_vocab.txt"
SAMPLE_GT_PATH = REPO_ROOT / "04-du-lieu/sampleGroundTruth.ts"

VIETHTR_RAW_DIR = Path("/home/antigravity/flash_v4_train/dataset/viethtr_raw")
V41_VIETHTR_VAL = Path("/home/antigravity/flash_v4_train/dataset/viethtr/val_viethtr.jsonl")
OUT_ROOT = Path("/home/antigravity/flash_v4_train/dataset_v42")

MAX_LABEL_LEN = 96
MAX_IMG_HEIGHT = 64
MAX_IMG_WIDTH = 1536

VINTEXT_GDRIVE_ID = "1UUQhNvzgpZy7zXBFQp0Qox-BBjunZ0ml"


def load_allowed_chars(vocab_path: Path) -> Set[str]:
    lines = vocab_path.read_text(encoding="utf-8").splitlines()
    tokens = [line for line in lines if len(line) > 0]
    if not tokens or tokens[0] != "<blank>":
        raise ValueError(f"Invalid vocab file {vocab_path}: missing <blank> at line 1")
    return set(tokens) - {"<blank>"}


def normalize_label(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFC", text)
    s = (
        s.replace("–", "-")
        .replace("—", "-")
        .replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
    )
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_forbidden_ground_truth(ts_path: Path) -> Set[str]:
    """Extract all ground-truth text/plainText strings from sampleGroundTruth.ts."""
    raw = ts_path.read_text(encoding="utf-8")
    forbidden: Set[str] = set()

    # Match single-quoted TS properties: text: '...' or plainText: '...'
    prop_pattern = re.compile(r"\b(?:text|plainText)\s*:\s*'((?:\\'|[^'])*)'")
    for m in prop_pattern.finditer(raw):
        val = m.group(1).replace("\\'", "'").replace('\\"', '"').replace("\\n", "\n")
        for line in val.splitlines():
            norm = normalize_label(line)
            if norm:
                forbidden.add(norm)

    # Also match concatenated expectedText / expectedPlainText lines
    const_pattern = re.compile(r"const\s+expected(?:Text|PlainText)\s*=\s*(.*?);", re.DOTALL)
    for cm in const_pattern.finditer(raw):
        for sm in re.finditer(r"'((?:\\'|[^'])*)'", cm.group(1)):
            val = sm.group(1).replace("\\'", "'").replace("\\n", "\n")
            for line in val.splitlines():
                norm = normalize_label(line)
                if norm:
                    forbidden.add(norm)

    return forbidden


def is_leaked_text(norm: str, forbidden_texts: Set[str]) -> bool:
    if norm in forbidden_texts:
        return True
    if len(norm) >= 12:
        for ft in forbidden_texts:
            if len(ft) >= 12 and (norm in ft or ft in norm):
                return True
    return False


def is_clean_label(
    norm: str,
    allowed_chars: Set[str],
    forbidden_texts: Set[str],
    min_len: int = 1,
    max_len: int = MAX_LABEL_LEN,
) -> Tuple[bool, str]:
    if not norm or len(norm) < min_len:
        return False, "empty"
    if len(norm) > max_len:
        return False, "too_long"
    if any(ch not in allowed_chars for ch in norm):
        return False, "oov"
    if is_leaked_text(norm, forbidden_texts):
        return False, "leaked"
    return True, "ok"


def to_rgb_white_bg(im: Image.Image) -> Image.Image:
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    if im.mode != "RGB":
        return im.convert("RGB")
    return im


def resize_max_height(
    im: Image.Image,
    max_h: int = MAX_IMG_HEIGHT,
    max_w: int = MAX_IMG_WIDTH,
) -> Optional[Image.Image]:
    im = to_rgb_white_bg(im)
    w, h = im.size
    if w < 4 or h < 4:
        return None
    scale = 1.0
    if h > max_h:
        scale = min(scale, max_h / float(h))
    if w * scale > max_w:
        scale = min(scale, max_w / float(w))
    if scale < 1.0:
        new_w = max(8, int(round(w * scale)))
        new_h = max(8, int(round(h * scale)))
        im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return im


def decode_image_entry(img_entry) -> Optional[Image.Image]:
    if img_entry is None:
        return None
    try:
        if isinstance(img_entry, dict):
            raw_bytes = img_entry.get("bytes")
            if raw_bytes is not None:
                return Image.open(io.BytesIO(raw_bytes))
            if img_entry.get("path"):
                return Image.open(img_entry["path"])
            return None
        if isinstance(img_entry, (bytes, bytearray)):
            return Image.open(io.BytesIO(img_entry))
    except Exception:
        return None
    return None


def write_jsonl(path: Path, records: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_jsonl_texts(path: Path) -> Set[str]:
    texts: Set[str] = set()
    if not path.exists():
        return texts
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                t = normalize_label(obj.get("text", ""))
                if t:
                    texts.add(t)
            except Exception:
                continue
    return texts


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024.0 * 1024.0)


# ---------------------------------------------------------------------------
# HTTP Range ZIP Reader (for large remote zips without downloading full file)
# ---------------------------------------------------------------------------

class RemoteZipReader:
    def __init__(self, url: str, headers: Optional[Dict[str, str]] = None, pool_size: int = 24):
        self.url = url
        self.headers = headers or {}
        self.sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
        self.sess.mount("https://", adapter)
        self.sess.mount("http://", adapter)
        self.entries: Dict[str, Tuple[int, int, int, int]] = {}  # name -> (comp_method, comp_sz, uncomp_sz, rel_off)
        self._load_central_directory()

    def _get_range(self, start: int, end: int, retries: int = 4) -> bytes:
        hdrs = dict(self.headers)
        hdrs["Range"] = f"bytes={start}-{end}"
        last_err = None
        for attempt in range(retries):
            try:
                resp = self.sess.get(self.url, headers=hdrs, timeout=45)
                if resp.status_code in (200, 206):
                    return resp.content
                last_err = RuntimeError(f"HTTP {resp.status_code}")
            except Exception as exc:
                last_err = exc
            time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Range fetch failed ({start}-{end}): {last_err}")

    def _load_central_directory(self) -> None:
        head = self.sess.head(self.url, headers=self.headers, allow_redirects=True, timeout=30)
        self.url = head.url
        if "Content-Length" in head.headers:
            total_size = int(head.headers["Content-Length"])
        else:
            probe = self.sess.get(
                self.url,
                headers={**self.headers, "Range": "bytes=0-0"},
                timeout=30,
            )
            cr = probe.headers.get("Content-Range", "")
            total_size = int(cr.split("/")[-1])

        tail_start = max(0, total_size - 65536)
        tail = self._get_range(tail_start, total_size - 1)
        eocd_idx = tail.rfind(b"PK\x05\x06")
        if eocd_idx == -1:
            raise RuntimeError("ZIP EOCD not found")
        _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack("<IHHHHIIH", tail[eocd_idx : eocd_idx + 22])

        z64_loc = tail.rfind(b"PK\x06\x07")
        if z64_loc != -1:
            _, _, z64_off, _ = struct.unpack("<IIQI", tail[z64_loc : z64_loc + 20])
            z64_rec = self._get_range(z64_off, z64_off + 55)
            _, _, _, _, _, _, _, _, cd_size, cd_offset = struct.unpack("<IQHHIIQQQQ", z64_rec[:56])

        cd = self._get_range(cd_offset, cd_offset + cd_size - 1)
        pos = 0
        while pos + 46 <= len(cd):
            if cd[pos : pos + 4] != b"PK\x01\x02":
                break
            _, _, _, _, cm, _, _, _, csz, usz, fl, el, cl, _, _, _, ro = struct.unpack(
                "<4sHHHHHHIIIHHHHHII", cd[pos : pos + 46]
            )
            name = cd[pos + 46 : pos + 46 + fl].decode("utf-8", errors="replace")
            extra = cd[pos + 46 + fl : pos + 46 + fl + el]
            pos += 46 + fl + el + cl
            if csz == 0xFFFFFFFF or usz == 0xFFFFFFFF or ro == 0xFFFFFFFF:
                ep = 0
                while ep + 4 <= len(extra):
                    eid, esz = struct.unpack("<HH", extra[ep : ep + 4])
                    ed = extra[ep + 4 : ep + 4 + esz]
                    ep += 4 + esz
                    if eid == 0x0001:
                        off = 0
                        if usz == 0xFFFFFFFF:
                            usz = struct.unpack("<Q", ed[off : off + 8])[0]
                            off += 8
                        if csz == 0xFFFFFFFF:
                            csz = struct.unpack("<Q", ed[off : off + 8])[0]
                            off += 8
                        if ro == 0xFFFFFFFF:
                            ro = struct.unpack("<Q", ed[off : off + 8])[0]
                            off += 8
            self.entries[name] = (cm, csz, usz, ro)

    def read_member(self, name: str) -> bytes:
        cm, csz, _, ro = self.entries[name]
        raw = self._get_range(ro, ro + 30 + 256 + csz + 64 - 1)
        if raw[:4] != b"PK\x03\x04":
            raise RuntimeError(f"Bad local file header for {name}")
        lf, le = struct.unpack("<HH", raw[26:30])
        start = 30 + lf + le
        cdata = raw[start : start + csz]
        if len(cdata) < csz:
            extra_raw = self._get_range(ro + start + len(cdata), ro + start + csz - 1)
            cdata = cdata + extra_raw
        if cm == 0:
            return cdata
        if cm == 8:
            return zlib.decompress(cdata, -zlib.MAX_WBITS)
        raise ValueError(f"Unsupported compression method {cm} for {name}")


# ---------------------------------------------------------------------------
# Source 1: VietHTR-Line shard 2/2
# ---------------------------------------------------------------------------

def prepare_viethtr_s2(
    allowed_chars: Set[str],
    forbidden_texts: Set[str],
    max_samples: int = 4000,
) -> dict:
    t0 = time.time()
    out_dir = OUT_ROOT / "viethtr_s2"
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = VIETHTR_RAW_DIR / "data/train-00001-of-00002.parquet"
    if not parquet_path.exists():
        print("[1/4 VietHTR-s2] Downloading data/train-00001-of-00002.parquet...", flush=True)
        VIETHTR_RAW_DIR.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id="HenryBui/vietnamese_handwriting_line_ocr",
            filename="data/train-00001-of-00002.parquet",
            repo_type="dataset",
            local_dir=str(VIETHTR_RAW_DIR),
        )
        parquet_path = Path(downloaded)
    else:
        print(f"[1/4 VietHTR-s2] Using cached {parquet_path}", flush=True)

    v41_val_texts = load_jsonl_texts(V41_VIETHTR_VAL)
    print(f"[1/4 VietHTR-s2] Loaded {len(v41_val_texts)} v4.1 val texts for anti-leakage", flush=True)

    pf = pq.ParquetFile(parquet_path)
    col_names = pf.schema_arrow.names
    img_col = next((c for c in ("image", "img", "file") if c in col_names), None)
    txt_col = next((c for c in ("content", "text", "label", "transcription") if c in col_names), None)
    if img_col is None or txt_col is None:
        raise ValueError(f"Unsupported columns in {parquet_path}: {col_names}")

    stats = Counter()
    stats["total_rows"] = pf.metadata.num_rows
    records: List[dict] = []

    for batch in pf.iter_batches(batch_size=256, columns=[img_col, txt_col]):
        data = batch.to_pydict()
        for img_entry, raw_text in zip(data[img_col], data[txt_col]):
            if len(records) >= max_samples:
                break
            norm = normalize_label(raw_text)
            ok, reason = is_clean_label(norm, allowed_chars, forbidden_texts)
            if not ok:
                stats[f"dropped_{reason}"] += 1
                continue
            if norm in v41_val_texts:
                stats["dropped_val_overlap"] += 1
                continue

            im = decode_image_entry(img_entry)
            if im is None:
                stats["dropped_bad_image"] += 1
                continue
            im = resize_max_height(im, max_h=MAX_IMG_HEIGHT, max_w=MAX_IMG_WIDTH)
            if im is None:
                stats["dropped_bad_image"] += 1
                continue

            out_path = (images_dir / f"train_{len(records):05d}.png").resolve()
            im.save(out_path, format="PNG", compress_level=6)
            records.append({"image": str(out_path), "text": norm, "source": "viethtr_s2"})
            stats["kept"] += 1
        if len(records) >= max_samples:
            break

    manifest = out_dir / "train_viethtr_s2.jsonl"
    write_jsonl(manifest, records)
    summary = {
        "source": "viethtr_s2",
        "train_lines": len(records),
        "val_lines": 0,
        "train_manifest": str(manifest),
        "size_mb": round(dir_size_mb(out_dir), 2),
        "stats": dict(stats),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[1/4 VietHTR-s2] Done: train={len(records)} ({summary['size_mb']} MB) in {summary['elapsed_sec']}s", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Source 2: HANDS-VNOnDB Line (vklinhhh/2_vnondb_line)
# ---------------------------------------------------------------------------

def prepare_vnondb(
    allowed_chars: Set[str],
    forbidden_texts: Set[str],
    max_train: int = 6500,
    max_val: int = 500,
) -> dict:
    t0 = time.time()
    out_dir = OUT_ROOT / "vnondb"
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    print("[2/4 VNOnDB] Downloading vklinhhh/2_vnondb_line train & test parquet...", flush=True)
    train_pq = Path(hf_hub_download("vklinhhh/2_vnondb_line", "data/train-00000-of-00001.parquet", repo_type="dataset"))
    test_pq = Path(hf_hub_download("vklinhhh/2_vnondb_line", "data/test-00000-of-00001.parquet", repo_type="dataset"))

    def extract_split(pq_path: Path, split_name: str, cap: int, forbid_set: Set[str]) -> Tuple[List[dict], Counter, Set[str]]:
        pf = pq.ParquetFile(pq_path)
        st = Counter()
        st["total_rows"] = pf.metadata.num_rows
        recs: List[dict] = []
        seen_texts: Set[str] = set()
        for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
            data = batch.to_pydict()
            for img_entry, raw_text in zip(data["image"], data["label"]):
                if len(recs) >= cap:
                    break
                norm = normalize_label(raw_text)
                ok, reason = is_clean_label(norm, allowed_chars, forbidden_texts)
                if not ok:
                    st[f"dropped_{reason}"] += 1
                    continue
                if norm in forbid_set:
                    st["dropped_val_overlap"] += 1
                    continue
                im = decode_image_entry(img_entry)
                if im is None:
                    st["dropped_bad_image"] += 1
                    continue
                im = resize_max_height(im, max_h=MAX_IMG_HEIGHT, max_w=MAX_IMG_WIDTH)
                if im is None:
                    st["dropped_bad_image"] += 1
                    continue
                out_path = (images_dir / f"{split_name}_{len(recs):05d}.png").resolve()
                im.save(out_path, format="PNG", compress_level=6)
                recs.append({"image": str(out_path), "text": norm, "source": "vnondb"})
                seen_texts.add(norm)
                st["kept"] += 1
            if len(recs) >= cap:
                break
        return recs, st, seen_texts

    # Build val first so train never overlaps with val texts
    val_records, val_stats, val_texts = extract_split(test_pq, "val", max_val, set())
    train_records, train_stats, _ = extract_split(train_pq, "train", max_train, val_texts)

    train_manifest = out_dir / "train_vnondb.jsonl"
    val_manifest = out_dir / "val_vnondb.jsonl"
    write_jsonl(train_manifest, train_records)
    write_jsonl(val_manifest, val_records)

    summary = {
        "source": "vnondb",
        "train_lines": len(train_records),
        "val_lines": len(val_records),
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "size_mb": round(dir_size_mb(out_dir), 2),
        "train_stats": dict(train_stats),
        "val_stats": dict(val_stats),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[2/4 VNOnDB] Done: train={len(train_records)} val={len(val_records)} "
        f"({summary['size_mb']} MB) in {summary['elapsed_sec']}s",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Source 3: UIT-HWDB line (vng08/UIT-HWDB via HTTP Range)
# ---------------------------------------------------------------------------

def prepare_uit_hwdb(
    allowed_chars: Set[str],
    forbidden_texts: Set[str],
    max_train: int = 6000,
    max_val: int = 500,
    seed: int = 42,
) -> dict:
    t0 = time.time()
    out_dir = OUT_ROOT / "uit_hwdb"
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    print("[3/4 UIT-HWDB] Reading central directory of vng08/UIT-HWDB/UIT-HWDB.zip...", flush=True)
    zip_url = hf_hub_url("vng08/UIT-HWDB", "UIT-HWDB.zip", repo_type="dataset")
    rz = RemoteZipReader(zip_url, pool_size=24)

    label_names = sorted(
        n for n in rz.entries
        if n.startswith("UIT-HWDB/line/")
        and n.endswith("label.json")
        and "__MACOSX" not in n
        and "/._" not in n
    )
    print(f"[3/4 UIT-HWDB] Fetching {len(label_names)} label.json files...", flush=True)

    def fetch_json(name: str):
        raw = rz.read_member(name)
        return name, json.loads(raw.decode("utf-8"))

    with ThreadPoolExecutor(max_workers=20) as ex:
        label_maps = list(ex.map(fetch_json, label_names))

    # Group clean items by split & writer folder so val/train writers are strictly disjoint
    test_writers: Dict[str, List[Tuple[str, str]]] = {}
    train_writers: Dict[str, List[Tuple[str, str]]] = {}
    stats = Counter()

    for lbl_path, mapping in label_maps:
        # e.g. UIT-HWDB/line/train_data/135/label.json
        parts = lbl_path.split("/")
        split_tag = parts[2]  # train_data or test_data
        writer_id = parts[3]
        folder = "/".join(parts[:4])
        for img_fn, raw_text in mapping.items():
            stats["total_rows"] += 1
            entry_name = f"{folder}/{img_fn}"
            if entry_name not in rz.entries:
                stats["dropped_missing_img"] += 1
                continue
            norm = normalize_label(raw_text)
            ok, reason = is_clean_label(norm, allowed_chars, forbidden_texts)
            if not ok:
                stats[f"dropped_{reason}"] += 1
                continue
            bucket = test_writers if split_tag == "test_data" else train_writers
            bucket.setdefault(writer_id, []).append((entry_name, norm))

    # Build val candidates: all test_writers first, then held-out train_writers until max_val
    val_candidates: List[Tuple[str, str]] = []
    for wid in sorted(test_writers):
        for item in test_writers[wid]:
            if len(val_candidates) < max_val:
                val_candidates.append(item)

    train_wids = sorted(train_writers.keys())
    rng = random.Random(seed)
    rng.shuffle(train_wids)

    heldout_wids: Set[str] = set()
    for wid in train_wids:
        if len(val_candidates) >= max_val:
            break
        heldout_wids.add(wid)
        for item in train_writers[wid]:
            if len(val_candidates) >= max_val:
                break
            val_candidates.append(item)

    val_texts = {txt for _, txt in val_candidates}
    train_candidates: List[Tuple[str, str]] = []
    for wid in train_wids:
        if wid in heldout_wids:
            continue
        for entry_name, norm in train_writers[wid]:
            if norm in val_texts:
                stats["dropped_val_overlap"] += 1
                continue
            train_candidates.append((entry_name, norm))
            if len(train_candidates) >= max_train:
                break
        if len(train_candidates) >= max_train:
            break

    print(
        f"[3/4 UIT-HWDB] Selected train={len(train_candidates)}, val={len(val_candidates)}. "
        f"Fetching images via HTTP Range...",
        flush=True,
    )

    def fetch_and_save(args: Tuple[int, str, str, str]) -> Optional[dict]:
        idx, split_name, entry_name, norm = args
        try:
            raw = rz.read_member(entry_name)
            im = Image.open(io.BytesIO(raw))
            im = resize_max_height(im, max_h=MAX_IMG_HEIGHT, max_w=MAX_IMG_WIDTH)
            if im is None:
                return None
            out_path = (images_dir / f"{split_name}_{idx:05d}.png").resolve()
            im.save(out_path, format="PNG", compress_level=6)
            return {"image": str(out_path), "text": norm, "source": "uit_hwdb"}
        except Exception:
            return None

    val_tasks = [(i, "val", en, txt) for i, (en, txt) in enumerate(val_candidates)]
    train_tasks = [(i, "train", en, txt) for i, (en, txt) in enumerate(train_candidates)]

    val_records: List[dict] = []
    with ThreadPoolExecutor(max_workers=24) as ex:
        for res in ex.map(fetch_and_save, val_tasks):
            if res is not None:
                val_records.append(res)
            else:
                stats["dropped_bad_image"] += 1

    train_records: List[dict] = []
    done = 0
    with ThreadPoolExecutor(max_workers=24) as ex:
        for res in ex.map(fetch_and_save, train_tasks):
            done += 1
            if res is not None:
                train_records.append(res)
            else:
                stats["dropped_bad_image"] += 1
            if done % 1500 == 0 or done == len(train_tasks):
                print(f"[3/4 UIT-HWDB] Downloaded & saved {done}/{len(train_tasks)} train images", flush=True)

    # Final anti-overlap safety check
    final_val_texts = {r["text"] for r in val_records}
    train_records = [r for r in train_records if r["text"] not in final_val_texts]

    train_manifest = out_dir / "train_uit.jsonl"
    val_manifest = out_dir / "val_uit.jsonl"
    write_jsonl(train_manifest, train_records)
    write_jsonl(val_manifest, val_records)

    stats["kept_train"] = len(train_records)
    stats["kept_val"] = len(val_records)
    summary = {
        "source": "uit_hwdb",
        "train_lines": len(train_records),
        "val_lines": len(val_records),
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "size_mb": round(dir_size_mb(out_dir), 2),
        "stats": dict(stats),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[3/4 UIT-HWDB] Done: train={len(train_records)} val={len(val_records)} "
        f"({summary['size_mb']} MB) in {summary['elapsed_sec']}s",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Source 4: Real Printed / Scene Text (SEACrowd/vintext via HTTP Range)
# ---------------------------------------------------------------------------

def resolve_gdrive_download_url(file_id: str) -> str:
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
    m_action = re.search(r'action="([^"]+)"', html)
    inputs = dict(re.findall(r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"', html))
    if m_action and inputs:
        return m_action.group(1) + "?" + urlencode(inputs)
    return url


def warp_quad_crop(img_bgr: np.ndarray, pts: List[Tuple[float, float]]) -> Optional[Image.Image]:
    # pts = [TL, TR, BR, BL]
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = pts
    w_top = math.hypot(x2 - x1, y2 - y1)
    w_bot = math.hypot(x3 - x4, y3 - y4)
    h_left = math.hypot(x4 - x1, y4 - y1)
    h_right = math.hypot(x3 - x2, y3 - y2)

    box_w = int(round(max(w_top, w_bot)))
    box_h = int(round(max(h_left, h_right)))
    if box_w < 10 or box_h < 10:
        return None

    # Reject upside-down / backwards orientation
    if (x2 + x3) <= (x1 + x4) or (y3 + y4) <= (y1 + y2):
        return None

    src = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], dtype=np.float32)
    dst = np.array([[0, 0], [box_w - 1, 0], [box_w - 1, box_h - 1], [0, box_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    crop_bgr = cv2.warpPerspective(
        img_bgr, M, (box_w, box_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop_rgb)


def prepare_real_printed(
    allowed_chars: Set[str],
    forbidden_texts: Set[str],
    max_train: int = 3000,
    max_per_text: int = 12,
    seed: int = 42,
) -> dict:
    t0 = time.time()
    out_dir = OUT_ROOT / "real_printed"
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    print("[4/4 VinText] Resolving Google Drive URL & reading ZIP central directory...", flush=True)
    dl_url = resolve_gdrive_download_url(VINTEXT_GDRIVE_ID)
    rz = RemoteZipReader(dl_url, headers={"User-Agent": "Mozilla/5.0"}, pool_size=12)

    train_imgs = sorted(
        n for n in rz.entries
        if "train_images/" in n and not n.endswith("/") and n.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    rng = random.Random(seed)
    rng.shuffle(train_imgs)

    print(f"[4/4 VinText] Found {len(train_imgs)} scene images; fetching subset until {max_train} crops...", flush=True)

    records: List[dict] = []
    text_counts: Counter = Counter()
    stats = Counter()
    batch_size = 24

    def fetch_img_and_gt(img_entry: str):
        stem = Path(img_entry).stem  # e.g. im0722
        img_id = int(stem[2:])
        gt_entry = f"vietnamese/labels/gt_{img_id}.txt"
        if gt_entry not in rz.entries:
            return None
        img_bytes = rz.read_member(img_entry)
        gt_bytes = rz.read_member(gt_entry)
        return img_entry, img_bytes, gt_bytes

    for start in range(0, len(train_imgs), batch_size):
        if len(records) >= max_train:
            break
        chunk = train_imgs[start : start + batch_size]
        with ThreadPoolExecutor(max_workers=10) as ex:
            results = list(ex.map(fetch_img_and_gt, chunk))

        for item in results:
            if item is None or len(records) >= max_train:
                continue
            _, img_bytes, gt_bytes = item
            stats["pages_fetched"] += 1

            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                stats["dropped_bad_image"] += 1
                continue

            gt_lines = gt_bytes.decode("utf-8", errors="replace").splitlines()
            for line in gt_lines:
                if len(records) >= max_train:
                    break
                parts = line.split(",", 8)
                if len(parts) != 9:
                    continue
                raw_txt = parts[8].strip()
                if raw_txt == "###":
                    stats["dropped_unreadable_tag"] += 1
                    continue
                norm = normalize_label(raw_txt)
                ok, reason = is_clean_label(norm, allowed_chars, forbidden_texts)
                if not ok:
                    stats[f"dropped_{reason}"] += 1
                    continue
                if text_counts[norm] >= max_per_text:
                    stats["dropped_duplicate_cap"] += 1
                    continue

                try:
                    coords = [float(v) for v in parts[:8]]
                except ValueError:
                    continue
                pts = [(coords[0], coords[1]), (coords[2], coords[3]), (coords[4], coords[5]), (coords[6], coords[7])]

                # Skip strongly vertical text strips
                box_w = max(math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]),
                            math.hypot(pts[2][0] - pts[3][0], pts[2][1] - pts[3][1]))
                box_h = max(math.hypot(pts[3][0] - pts[0][0], pts[3][1] - pts[0][1]),
                            math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]))
                if len(norm) >= 2 and box_h > 1.5 * box_w:
                    stats["dropped_vertical"] += 1
                    continue
                if len(norm) == 1 and box_h > 2.5 * box_w:
                    stats["dropped_vertical"] += 1
                    continue

                crop = warp_quad_crop(img_bgr, pts)
                if crop is None:
                    stats["dropped_tiny_or_flipped"] += 1
                    continue
                crop = resize_max_height(crop, max_h=MAX_IMG_HEIGHT, max_w=MAX_IMG_WIDTH)
                if crop is None:
                    stats["dropped_tiny_or_flipped"] += 1
                    continue

                out_path = (images_dir / f"train_{len(records):05d}.png").resolve()
                crop.save(out_path, format="PNG", compress_level=6)
                records.append({"image": str(out_path), "text": norm, "source": "real_printed"})
                text_counts[norm] += 1
                stats["kept"] += 1

        print(
            f"[4/4 VinText] Progress: pages={stats['pages_fetched']} -> {len(records)}/{max_train} crops",
            flush=True,
        )

    manifest = out_dir / "train_real_printed.jsonl"
    write_jsonl(manifest, records)
    summary = {
        "source": "real_printed",
        "origin": "SEACrowd/vintext",
        "train_lines": len(records),
        "val_lines": 0,
        "unique_texts": len(text_counts),
        "train_manifest": str(manifest),
        "size_mb": round(dir_size_mb(out_dir), 2),
        "stats": dict(stats),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[4/4 VinText] Done: train={len(records)} (unique={len(text_counts)}, "
        f"{summary['size_mb']} MB) in {summary['elapsed_sec']}s",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare multi-domain real datasets for Flash OCR v4.2")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["viethtr_s2", "vnondb", "uit_hwdb", "real_printed"],
        choices=["viethtr_s2", "vnondb", "uit_hwdb", "real_printed"],
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    allowed_chars = load_allowed_chars(VOCAB_PATH)
    forbidden_texts = extract_forbidden_ground_truth(SAMPLE_GT_PATH)
    print(
        f"Loaded vocab ({len(allowed_chars)} chars) and {len(forbidden_texts)} forbidden GT lines",
        flush=True,
    )

    summaries = {}
    for src in args.sources:
        if src == "viethtr_s2":
            summaries[src] = prepare_viethtr_s2(allowed_chars, forbidden_texts)
        elif src == "vnondb":
            summaries[src] = prepare_vnondb(allowed_chars, forbidden_texts)
        elif src == "uit_hwdb":
            summaries[src] = prepare_uit_hwdb(allowed_chars, forbidden_texts, seed=args.seed)
        elif src == "real_printed":
            summaries[src] = prepare_real_printed(allowed_chars, forbidden_texts, seed=args.seed)

    merged_sources = {}
    for src in ("viethtr_s2", "vnondb", "uit_hwdb", "real_printed"):
        if src in summaries:
            merged_sources[src] = summaries[src]
        else:
            sp = OUT_ROOT / src / "stats.json"
            if sp.exists():
                try:
                    merged_sources[src] = json.loads(sp.read_text(encoding="utf-8"))
                except Exception:
                    pass

    total_summary = {
        "out_root": str(OUT_ROOT),
        "total_size_mb": round(dir_size_mb(OUT_ROOT), 2),
        "sources": merged_sources,
    }
    (OUT_ROOT / "dataset_v42_stats.json").write_text(
        json.dumps(total_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(total_summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
