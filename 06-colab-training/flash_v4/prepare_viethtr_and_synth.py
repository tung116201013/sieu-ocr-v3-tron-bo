#!/usr/bin/env python3
"""
Giai đoạn 2B: Chuẩn bị dữ liệu viết tay tiếng Việt (VietHTR-Line) từ parquet
và sinh dữ liệu tổng hợp đa font tiếng Việt cho Siêu OCR Flash v4.1.
"""

import argparse
import glob
import io
import json
import random
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFilter, ImageFont


REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
VOCAB_PATH = REPO_ROOT / "05-models/flash_vocab.txt"
SYLLABLES_PATH = REPO_ROOT / "04-du-lieu/am_tiet_vi.txt"
GOLD_DIR = REPO_ROOT / "04-du-lieu/ocr-teachers-toan11-full/gold_standard"

VIETHTR_TRAIN_PARQUET = Path("/home/antigravity/flash_v4_train/dataset/viethtr_raw/data/train-00000-of-00002.parquet")
VIETHTR_TEST_PARQUET = Path("/home/antigravity/flash_v4_train/dataset/viethtr_raw/data/test-00000-of-00001.parquet")
VIETHTR_OUT_DIR = Path("/home/antigravity/flash_v4_train/dataset/viethtr")
SYNTH_OUT_DIR = Path("/home/antigravity/flash_v4_train/dataset/synth")

MAX_LABEL_LEN = 96
FONT_SEARCH_PATTERNS = [
    "/usr/share/fonts/truetype/dejavu/DejaVu*.ttf",
    "/usr/share/fonts/truetype/liberation/Liberation*.ttf",
    "/usr/share/fonts/truetype/freefont/Free*.ttf",
]
LATEX_2D_TOKENS = (
    r"\frac",
    r"\begin",
    r"\end",
    r"\sum",
    r"\int",
    r"\sqrt",
    r"\lim",
    r"\overrightarrow",
    r"\widehat",
    r"\overline",
    r"\underline",
    r"\left",
    r"\right",
    r"\cdot",
    r"\times",
)


def load_allowed_chars(vocab_path: Path) -> set[str]:
    lines = vocab_path.read_text(encoding="utf-8").splitlines()
    vocab = [line for line in lines if len(line) > 0]
    return set(vocab) - {"<blank>"}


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


def is_valid_label(text: str, allowed_chars: set[str], min_len: int = 1, max_len: int = MAX_LABEL_LEN) -> bool:
    if not text or len(text) < min_len or len(text) > max_len:
        return False
    return all(ch in allowed_chars for ch in text)


def resize_line_height(img: Image.Image, target_h: int, max_w: int = 1536) -> Image.Image:
    w, h = img.size
    if w <= 0 or h <= 0:
        return img
    new_w = max(16, int(round(w * (target_h / float(h)))))
    if new_w > max_w:
        new_w = max_w
    if (w, h) == (new_w, target_h):
        return img
    return img.resize((new_w, target_h), Image.Resampling.LANCZOS)


def decode_parquet_image(img_entry) -> Image.Image | None:
    if img_entry is None:
        return None
    if isinstance(img_entry, dict):
        raw_bytes = img_entry.get("bytes")
        if raw_bytes is not None:
            im = Image.open(io.BytesIO(raw_bytes))
        elif img_entry.get("path"):
            im = Image.open(img_entry["path"])
        else:
            return None
    elif isinstance(img_entry, (bytes, bytearray)):
        im = Image.open(io.BytesIO(img_entry))
    else:
        return None

    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return im.convert("RGB")


def process_viethtr_split(
    parquet_path: Path,
    split_name: str,
    images_dir: Path,
    allowed_chars: set[str],
    max_samples: int,
    target_h: int = 64,
) -> tuple[list[dict], dict]:
    pf = pq.ParquetFile(parquet_path)
    col_names = pf.schema_arrow.names
    print(f"[VietHTR:{split_name}] File={parquet_path.name} rows={pf.metadata.num_rows} cols={col_names}", flush=True)

    img_col = next((c for c in ("image", "img", "file") if c in col_names), None)
    txt_col = next((c for c in ("content", "text", "label", "transcription") if c in col_names), None)
    if img_col is None or txt_col is None:
        raise ValueError(f"Unsupported parquet columns in {parquet_path}: {col_names}")

    records = []
    stats = {
        "total_rows": pf.metadata.num_rows,
        "kept": 0,
        "dropped_empty": 0,
        "dropped_too_long": 0,
        "dropped_oov": 0,
        "dropped_bad_image": 0,
    }

    for batch in pf.iter_batches(batch_size=256, columns=[img_col, txt_col]):
        data = batch.to_pydict()
        for img_entry, raw_text in zip(data[img_col], data[txt_col]):
            if len(records) >= max_samples:
                break
            norm = normalize_label(raw_text)
            if not norm:
                stats["dropped_empty"] += 1
                continue
            if len(norm) > MAX_LABEL_LEN:
                stats["dropped_too_long"] += 1
                continue
            if any(ch not in allowed_chars for ch in norm):
                stats["dropped_oov"] += 1
                continue

            img = decode_parquet_image(img_entry)
            if img is None:
                stats["dropped_bad_image"] += 1
                continue

            img = resize_line_height(img, target_h=target_h)
            out_path = (images_dir / f"{split_name}_{len(records):05d}.png").resolve()
            img.save(out_path, format="PNG", compress_level=6)

            records.append(
                {
                    "image": str(out_path),
                    "text": norm,
                    "source": "viethtr",
                }
            )
            stats["kept"] += 1

        if len(records) >= max_samples:
            break

    return records, stats


def prepare_viethtr(
    out_dir: Path,
    allowed_chars: set[str],
    max_train: int = 12000,
    max_val: int = 1000,
    target_h: int = 64,
) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    train_records, train_stats = process_viethtr_split(
        VIETHTR_TRAIN_PARQUET, "train", images_dir, allowed_chars, max_train, target_h=target_h
    )
    val_records, val_stats = process_viethtr_split(
        VIETHTR_TEST_PARQUET, "val", images_dir, allowed_chars, max_val, target_h=target_h
    )

    train_manifest = out_dir / "train_viethtr.jsonl"
    val_manifest = out_dir / "val_viethtr.jsonl"
    write_jsonl(train_manifest, train_records)
    write_jsonl(val_manifest, val_records)

    summary = {
        "train_lines": len(train_records),
        "val_lines": len(val_records),
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "train_stats": train_stats,
        "val_stats": val_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VietHTR] Done: train={len(train_records)} val={len(val_records)} in {summary['elapsed_sec']}s", flush=True)
    return summary


def write_jsonl(path: Path, records: list[dict]) -> None:
    content = "\n".join(json.dumps(rec, ensure_ascii=False) for rec in records)
    if content:
        content += "\n"
    path.write_text(content, encoding="utf-8")


def verify_vietnamese_fonts(allowed_chars: set[str]) -> list[Path]:
    candidate_paths: list[Path] = []
    for pat in FONT_SEARCH_PATTERNS:
        candidate_paths.extend(Path(p) for p in sorted(glob.glob(pat)))

    check_chars = [ch for ch in sorted(allowed_chars) if ch != " "]
    diacritic_pairs = [
        ("a", "á"), ("a", "à"), ("a", "ả"), ("a", "ã"), ("a", "ạ"),
        ("a", "ă"), ("a", "â"), ("d", "đ"), ("e", "ê"), ("e", "ề"),
        ("o", "ô"), ("o", "ơ"), ("u", "ư"), ("y", "ỳ"),
        ("A", "Ă"), ("A", "Â"), ("D", "Đ"), ("E", "Ê"), ("O", "Ơ"), ("U", "Ư"),
    ]

    verified: list[Path] = []
    for fpath in candidate_paths:
        try:
            font = ImageFont.truetype(str(fpath), 28)
        except Exception:
            continue

        def render_char(ch: str) -> np.ndarray:
            im = Image.new("L", (40, 40), 255)
            draw = ImageDraw.Draw(im)
            draw.text((4, 4), ch, font=font, fill=0)
            return np.asarray(im)

        undef1 = render_char("\uffff")
        undef2 = render_char("\ufffe")

        ok = True
        for ch in check_chars:
            arr = render_char(ch)
            if np.all(arr == 255) or np.array_equal(arr, undef1) or np.array_equal(arr, undef2):
                ok = False
                break
        if not ok:
            continue

        for c1, c2 in diacritic_pairs:
            if np.array_equal(render_char(c1), render_char(c2)):
                ok = False
                break
        if ok:
            verified.append(fpath)

    if not verified:
        raise RuntimeError("No Vietnamese-capable TTF fonts found on system.")
    print(f"[Synth] Verified {len(verified)} Vietnamese TTF fonts.", flush=True)
    return verified


def load_syllables(syllables_path: Path, allowed_chars: set[str]) -> list[str]:
    sylls = []
    for line in syllables_path.read_text(encoding="utf-8").splitlines():
        s = normalize_label(line)
        if s and is_valid_label(s, allowed_chars, min_len=1, max_len=24):
            sylls.append(s)
    return sylls


def extract_gold_sentences(gold_dir: Path, allowed_chars: set[str]) -> tuple[list[str], list[str]]:
    md_files = sorted(gold_dir.glob("*.md"))
    train_lines: list[str] = []
    val_lines: list[str] = []

    for idx, md_path in enumerate(md_files):
        raw = md_path.read_text(encoding="utf-8")
        # Remove HTML comments and display math blocks
        text = re.sub(r"<!--.*?-->", " ", raw, flags=re.DOTALL)
        text = re.sub(r"\$\$.*?\$\$", "\n", text, flags=re.DOTALL)

        extracted: list[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if re.match(r"^\|?[\s\-:|]+\|?$", line):
                continue
            if any(tok in line for tok in LATEX_2D_TOKENS):
                continue

            line = re.sub(r"^#{1,6}\s+", "", line)
            line = re.sub(r"^>\s*", "", line)
            line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
            line = re.sub(r"\*(.*?)\*", r"\1", line)
            line = re.sub(r"`(.*?)`", r"\1", line)

            if "$" in line:
                if re.search(r"\\[a-zA-Z]+", line):
                    continue
                line = line.replace("$", "")

            line = normalize_label(line)
            if not line:
                continue

            parts = [p.strip() for p in line.split("|")] if "|" in line else [line]
            for part in parts:
                if not part:
                    continue
                if is_valid_label(part, allowed_chars, min_len=3, max_len=MAX_LABEL_LEN):
                    extracted.append(part)
                elif len(part) > MAX_LABEL_LEN:
                    for sent in re.split(r"(?<=[.!?;:])\s+", part):
                        sent = sent.strip()
                        if is_valid_label(sent, allowed_chars, min_len=3, max_len=MAX_LABEL_LEN):
                            extracted.append(sent)
                        elif len(sent) > MAX_LABEL_LEN:
                            words = sent.split()
                            cur: list[str] = []
                            cur_len = 0
                            for w in words:
                                add = len(w) + (1 if cur else 0)
                                if cur and cur_len + add > 85:
                                    seg = " ".join(cur)
                                    if is_valid_label(seg, allowed_chars, min_len=3, max_len=MAX_LABEL_LEN):
                                        extracted.append(seg)
                                    cur = [w]
                                    cur_len = len(w)
                                else:
                                    cur.append(w)
                                    cur_len += add
                            if cur:
                                seg = " ".join(cur)
                                if is_valid_label(seg, allowed_chars, min_len=3, max_len=MAX_LABEL_LEN):
                                    extracted.append(seg)

        if idx % 9 == 4:
            val_lines.extend(extracted)
        else:
            train_lines.extend(extracted)

    return train_lines, val_lines


class SyllableDeck:
    """Cycles through all syllables in random order before repeating any."""

    def __init__(self, syllables: list[str], rng: random.Random):
        self.base = list(syllables)
        self.rng = rng
        self.pool: list[str] = []
        self.seen: set[str] = set()

    def next_syllable(self) -> str:
        if not self.pool:
            self.pool = list(self.base)
            self.rng.shuffle(self.pool)
        s = self.pool.pop()
        self.seen.add(s)
        return s


def build_syllable_phrase(deck: SyllableDeck, rng: random.Random, allowed_chars: set[str]) -> str:
    n_words = rng.randint(3, 8)
    words = [deck.next_syllable() for _ in range(n_words)]

    # Capitalization variety (covers uppercase diacritics as well as natural text)
    cap_mode = rng.random()
    if cap_mode < 0.40:
        pass  # lowercase
    elif cap_mode < 0.68:
        words[0] = words[0].capitalize()
    elif cap_mode < 0.85:
        words = [w.capitalize() if rng.random() < 0.5 else w for w in words]
    else:
        words = [w.upper() for w in words]

    # Insert realistic numbers (~30%)
    if rng.random() < 0.30:
        num_kind = rng.random()
        if num_kind < 0.40:
            num_tok = str(rng.randint(0, 999))
        elif num_kind < 0.65:
            num_tok = str(rng.randint(1990, 2026))
        elif num_kind < 0.85:
            num_tok = f"{rng.randint(1, 99)},{rng.randint(1, 9)}"
        else:
            num_tok = f"{rng.randint(1, 100)}%"
        pos = rng.randint(0, len(words))
        words.insert(pos, num_tok)

    # Insert punctuation (~45%)
    if rng.random() < 0.45:
        p_kind = rng.random()
        if p_kind < 0.28 and len(words) >= 3:
            idx = rng.randint(0, len(words) - 2)
            words[idx] = words[idx] + rng.choice([",", ";", ":"])
        elif p_kind < 0.50:
            words[-1] = words[-1] + rng.choice([".", "!", "?"])
        elif p_kind < 0.68 and len(words) >= 3:
            idx = rng.randint(1, len(words) - 1)
            words.insert(idx, "-")
        elif p_kind < 0.84 and len(words) >= 3:
            i = rng.randint(0, len(words) - 2)
            j = rng.randint(i + 1, len(words) - 1)
            words[i] = "(" + words[i]
            words[j] = words[j] + ")"
        else:
            quote = rng.choice(['"', "'"])
            words[0] = quote + words[0]
            words[-1] = words[-1] + quote

    phrase = " ".join(words)
    phrase = normalize_label(phrase)
    while len(phrase) > MAX_LABEL_LEN and len(words) > 2:
        words.pop()
        phrase = normalize_label(" ".join(words))
    if not is_valid_label(phrase, allowed_chars, min_len=2, max_len=MAX_LABEL_LEN):
        phrase = " ".join(words[:3])[:MAX_LABEL_LEN].strip()
    return phrase


def render_synth_line(
    text: str,
    font_paths: list[Path],
    font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont],
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Image.Image:
    font_path = rng.choice(font_paths)
    font_size = rng.randint(22, 38)
    cache_key = (str(font_path), font_size)
    font = font_cache.get(cache_key)
    if font is None:
        font = ImageFont.truetype(str(font_path), font_size)
        font_cache[cache_key] = font

    # Measure text bounding box accurately so accents and descenders are never clipped
    dummy = Image.new("RGB", (16, 16))
    d_dummy = ImageDraw.Draw(dummy)
    bbox = d_dummy.textbbox((0, 0), text, font=font)
    text_w = max(8, bbox[2] - bbox[0])
    text_h = max(12, bbox[3] - bbox[1])

    pad_l = rng.randint(8, 22)
    pad_r = rng.randint(8, 22)
    pad_t = rng.randint(5, 13)
    pad_b = rng.randint(5, 13)

    w = text_w + pad_l + pad_r
    h = text_h + pad_t + pad_b

    # Background: ivory, off-white, or light gray paper
    paper_style = rng.random()
    base = rng.randint(218, 252)
    if paper_style < 0.45:
        # Ivory / warm paper
        bg_r = min(255, base + rng.randint(0, 6))
        bg_g = min(255, base - rng.randint(0, 6))
        bg_b = max(195, base - rng.randint(6, 18))
    elif paper_style < 0.80:
        # Neutral off-white / light gray
        bg_r = bg_g = bg_b = base
    else:
        # Cool light paper
        bg_r = max(205, base - rng.randint(2, 10))
        bg_g = max(208, base - rng.randint(0, 7))
        bg_b = min(255, base + rng.randint(0, 6))

    # Ink color with controlled contrast
    ink_base = rng.randint(0, 82)
    fg_r = max(0, min(115, ink_base + rng.randint(-8, 12)))
    fg_g = max(0, min(115, ink_base + rng.randint(-8, 10)))
    fg_b = max(0, min(125, ink_base + rng.randint(-6, 18)))

    img = Image.new("RGB", (w, h), (bg_r, bg_g, bg_b))
    draw = ImageDraw.Draw(img)
    draw.text((pad_l - bbox[0], pad_t - bbox[1]), text, font=font, fill=(fg_r, fg_g, fg_b))

    # Light realistic blur / noise / tiny tilt for ~40% of samples
    if rng.random() < 0.40:
        if rng.random() < 0.35:
            angle = rng.uniform(-1.2, 1.2)
            img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(bg_r, bg_g, bg_b))
        if rng.random() < 0.60:
            radius = rng.uniform(0.35, 0.90)
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))
        if rng.random() < 0.70:
            arr = np.asarray(img, dtype=np.float32)
            sigma = rng.uniform(2.5, 7.5)
            noise = np_rng.normal(0.0, sigma, size=arr.shape)
            arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr, mode="RGB")

    # Resize to 48-64px height to save disk and speed up data loading
    target_h = rng.randint(48, 64)
    img = resize_line_height(img, target_h=target_h)
    return img


def build_synth_split(
    split_name: str,
    total_count: int,
    gold_pool: list[str],
    deck: SyllableDeck,
    allowed_chars: set[str],
    font_paths: list[Path],
    font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont],
    images_dir: Path,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> list[dict]:
    n_gold = total_count // 2
    n_syll = total_count - n_gold

    # Prepare gold texts by cycling shuffled pool so every page segment is covered evenly
    shuffled_gold: list[str] = []
    while len(shuffled_gold) < n_gold:
        chunk = list(gold_pool)
        rng.shuffle(chunk)
        shuffled_gold.extend(chunk)
    gold_texts = shuffled_gold[:n_gold]

    syll_texts = [build_syllable_phrase(deck, rng, allowed_chars) for _ in range(n_syll)]

    items = [(t, "syll") for t in syll_texts] + [(t, "gold") for t in gold_texts]
    rng.shuffle(items)

    records: list[dict] = []
    for idx, (text, _) in enumerate(items):
        img = render_synth_line(text, font_paths, font_cache, rng, np_rng)
        out_path = (images_dir / f"{split_name}_{idx:05d}.png").resolve()
        img.save(out_path, format="PNG", compress_level=6)
        records.append(
            {
                "image": str(out_path),
                "text": text,
                "source": "synth",
            }
        )
        if (idx + 1) % 2000 == 0 or (idx + 1) == len(items):
            print(f"[Synth:{split_name}] Generated {idx + 1}/{len(items)}", flush=True)

    return records


def prepare_synth(
    out_dir: Path,
    allowed_chars: set[str],
    train_count: int = 8000,
    val_count: int = 400,
    seed: int = 42,
) -> dict:
    t0 = time.time()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    font_paths = verify_vietnamese_fonts(allowed_chars)
    syllables = load_syllables(SYLLABLES_PATH, allowed_chars)
    train_gold, val_gold = extract_gold_sentences(GOLD_DIR, allowed_chars)
    print(
        f"[Synth] Loaded {len(syllables)} syllables; gold lines train={len(train_gold)} val={len(val_gold)}",
        flush=True,
    )

    deck = SyllableDeck(syllables, rng)
    font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    train_records = build_synth_split(
        "train", train_count, train_gold, deck, allowed_chars, font_paths, font_cache, images_dir, rng, np_rng
    )
    train_syllable_coverage = len(deck.seen)

    val_records = build_synth_split(
        "val", val_count, val_gold, deck, allowed_chars, font_paths, font_cache, images_dir, rng, np_rng
    )

    train_manifest = out_dir / "train_synth.jsonl"
    val_manifest = out_dir / "val_synth.jsonl"
    write_jsonl(train_manifest, train_records)
    write_jsonl(val_manifest, val_records)

    summary = {
        "train_lines": len(train_records),
        "val_lines": len(val_records),
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "fonts_verified": len(font_paths),
        "total_syllables": len(syllables),
        "train_syllables_covered": train_syllable_coverage,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Synth] Done: train={len(train_records)} val={len(val_records)} "
        f"syllable_coverage={train_syllable_coverage}/{len(syllables)} in {summary['elapsed_sec']}s",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Prepare VietHTR-Line and Multi-Font Synth datasets for Flash v4.1")
    parser.add_argument("--viethtr-out", type=Path, default=VIETHTR_OUT_DIR)
    parser.add_argument("--synth-out", type=Path, default=SYNTH_OUT_DIR)
    parser.add_argument("--max-viethtr-train", type=int, default=12000)
    parser.add_argument("--max-viethtr-val", type=int, default=1000)
    parser.add_argument("--synth-train", type=int, default=8000)
    parser.add_argument("--synth-val", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only-viethtr", action="store_true")
    parser.add_argument("--only-synth", action="store_true")
    args = parser.parse_args()

    allowed_chars = load_allowed_chars(VOCAB_PATH)
    print(f"Loaded flash_vocab: {len(allowed_chars)} valid characters", flush=True)

    run_viethtr = not args.only_synth
    run_synth = not args.only_viethtr

    if run_viethtr:
        prepare_viethtr(
            args.viethtr_out,
            allowed_chars,
            max_train=args.max_viethtr_train,
            max_val=args.max_viethtr_val,
        )
    if run_synth:
        prepare_synth(
            args.synth_out,
            allowed_chars,
            train_count=args.synth_train,
            val_count=args.synth_val,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
