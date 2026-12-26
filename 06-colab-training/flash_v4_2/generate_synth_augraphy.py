#!/usr/bin/env python3
"""
Sinh bộ dữ liệu tổng hợp v4.2 (10,000 train + 400 val):
  - Phủ đủ 40 ký hiệu Toán/Lý/Hóa 1 dòng mới trong flash_v4.2_vocab.txt
  - Phủ đủ 8,875 âm tiết tiếng Việt + câu sạch từ Toán 11 Gold Standard
  - Tích hợp Augraphy & giả lập giấy ô ly / bóng đổ điện thoại / scan mờ
"""

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from augraphy import AugraphyPipeline, BadPhotoCopy, Brightness, DirtyDrum, InkBleed, LightingGradient, NoiseTexturize
    HAS_AUGRAPHY = True
except Exception:
    HAS_AUGRAPHY = False


REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
VOCAB_PATH = REPO_ROOT / "05-models/flash_v4.2_vocab.txt"
SYLLABLES_PATH = REPO_ROOT / "04-du-lieu/am_tiet_vi.txt"
GOLD_DIR = REPO_ROOT / "04-du-lieu/ocr-teachers-toan11-full/gold_standard"
DEFAULT_OUT = Path("/home/antigravity/flash_v4_train/dataset_v42/synth_v2")


MATH_TEMPLATES = [
    "∀x ∈ R, x² - {a}x + {b} ≥ 0",
    "∃x ∈ Z: {a}x + {b} ≤ {c}",
    "Δ = b² - 4ac = {a}² - 4·{b}·{c} ≥ 0",
    "x₁,₂ = (-b ± √Δ) / (2a)",
    "sin(α + β) = sinα·cosβ + cosα·sinβ",
    "cos(α - β) = cosα·cosβ + sinα·sinβ",
    "tan(α ± β) ≠ 0 với α, β ∈ (0; π/2)",
    "A ⊂ B ⇒ A ∪ B = B và A ∩ B = A",
    "x ∉ [{a}; {b}] ⇔ x < {a} hoặc x > {b}",
    "Góc α = {deg}°{min}′{sec}″ ≈ {rad} rad",
    "Vận tốc v = λ·f, bước sóng λ = {a}.{b} μm",
    "H₂SO₄ + 2NaOH → Na₂SO₄ + 2H₂O",
    "CaCO₃ → CaO + CO₂ (nhiệt độ t°)",
    "2H₂ + O₂ → 2H₂O; ΔH ≈ -{a} kJ",
    "Fe₂O₃ + 3CO → 2Fe + 3CO₂",
    "a³ + b³ = (a + b)(a² - ab + b²)",
    "a² - b² = (a - b)(a + b) với a, b ∈ R",
    "f(x) = √(x² + {a}) ≥ √{a} ≈ {b}.{c}",
    "∑ uₙ = u₁ + u₂ + u₃ + ... → ∞",
    "Tỉ số {a} × {b} ÷ {c} ≈ {d}.{e}",
    "Sai số chuẩn σ = {a}.{b}, trung bình μ = {c}.{d}",
    "Tần số góc ω = 2π/T = {a}π rad/s",
    "Góc lệch pha Δφ = θ₁ - θ₂ = ±π/{a}",
    "Tia α, β, γ có năng lượng E = h·c/λ",
    "Hàm số y = {a}x³ - {b}x² + {c}x - {d}",
    "Nghiệm x₀ = {a} ∈ D ⇒ f(x₀) = 0",
    "Bất đẳng thức: x² + y² ≥ 2xy (∀x, y ∈ R)",
    "Phương trình: cos(2x) = 1 - 2sin²x",
    "Tổng n số hạng đầu: Sₙ = n(u₁ + uₙ)/2",
    "Cấp số nhân: uₙ = u₁ × q^(n-1), q ≠ 0",
    "Với δ > 0 nhỏ tùy ý, |x - x₀| < δ ⇒ |f(x) - L| < ε",
]


def load_vocab(path: Path):
    return set(l for l in path.read_text(encoding="utf-8").splitlines() if l) - {"<blank>"}


def find_math_capable_fonts():
    """Find TTF fonts on Linux that render both Vietnamese diacritics and math symbols cleanly."""
    candidates = sorted(
        list(Path("/usr/share/fonts").rglob("*.ttf"))
        + list(Path("/usr/share/fonts").rglob("*.otf"))
    )
    good_vi = []
    good_math = []
    test_vi = "Tiếng Việt ấ ẫ ậ ữ ự Đ đ"
    test_math = "±×÷≤≥≠≈∞√παβΔθλμσω°∈⊂∪∩∀∃→⇒⇔∑²³₀₁₂₃"
    for fp in candidates:
        name = fp.name.lower()
        if any(bad in name for bad in ["emoji", "symbol", "unifont", "kacst", "lohit", "noto-color"]):
            continue
        try:
            f = ImageFont.truetype(str(fp), 28)
            bb1 = f.getbbox(test_vi)
            if not bb1 or (bb1[2] - bb1[0]) < 80:
                continue
            good_vi.append(str(fp))
            # Check if math glyphs are rendered (non-zero distinct width)
            ok_m = True
            for ch in ["≤", "≥", "√", "π", "∈", "→", "²", "₂"]:
                b = f.getbbox(ch)
                if not b or (b[2] - b[0]) <= 2:
                    ok_m = False
                    break
            if ok_m:
                good_math.append(str(fp))
        except Exception:
            continue
    return good_vi, good_math or good_vi


def load_gold_sentences(allowed: set[str]):
    sents = []
    for gf in sorted(GOLD_DIR.glob("*.md")):
        txt = re.sub(r"<!--.*?-->", " ", gf.read_text(encoding="utf-8"), flags=re.DOTALL)
        txt = re.sub(r"\$\$.*?\$\$", "\n", txt, flags=re.DOTALL)
        for line in txt.splitlines():
            line = re.sub(r"^#{1,6}\s+", "", line.strip())
            line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
            line = re.sub(r"\*(.*?)\*", r"\1", line)
            line = line.replace("–", "-").replace("—", "-").replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
            if "\\" in line or "$" in line or "|" in line:
                continue
            line = unicodedata.normalize("NFC", re.sub(r"\s+", " ", line)).strip()
            if 8 <= len(line) <= 72 and all(c in allowed for c in line):
                sents.append(line)
    return sents


def make_math_line(rng: random.Random, allowed: set[str]) -> str:
    tpl = rng.choice(MATH_TEMPLATES)
    s = tpl.format(
        a=rng.randint(1, 9),
        b=rng.randint(1, 9),
        c=rng.randint(1, 9),
        d=rng.randint(1, 9),
        e=rng.randint(0, 9),
        deg=rng.randint(15, 175),
        min=rng.randint(10, 59),
        sec=rng.randint(10, 59),
        rad=f"{rng.uniform(0.2, 3.1):.2f}",
    )
    s = unicodedata.normalize("NFC", s)
    # Fallback filter to allowed chars
    s = "".join(c for c in s if c in allowed)
    return s


def add_notebook_grid_or_shadow(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()
    mode = rng.random()
    if mode < 0.35:
        # Notebook ruled / grid lines (giấy ô ly)
        line_color = (rng.randint(185, 225), rng.randint(195, 230), rng.randint(205, 235))
        step_y = rng.randint(14, 24)
        for y in range(rng.randint(4, step_y), h, step_y):
            cv2.line(out, (0, y), (w, y), line_color, 1)
        if rng.random() < 0.5:
            step_x = rng.randint(16, 26)
            for x in range(rng.randint(4, step_x), w, step_x):
                cv2.line(out, (x, 0), (x, h), line_color, 1)
    elif mode < 0.70:
        # Phone shadow / uneven illumination gradient
        gx = np.linspace(rng.uniform(0.72, 1.05), rng.uniform(0.72, 1.05), w, dtype=np.float32)
        gy = np.linspace(rng.uniform(0.85, 1.05), rng.uniform(0.85, 1.05), h, dtype=np.float32)
        grad = np.outer(gy, gx)[..., None]
        out = np.clip(out.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    return out


def render_line(text: str, font_path: str, rng: random.Random, aug_pipe=None) -> np.ndarray:
    font_size = rng.randint(24, 38)
    font = ImageFont.truetype(font_path, font_size)
    bb = font.getbbox(text)
    tw = max(16, bb[2] - bb[0])
    th = max(16, bb[3] - bb[1])

    pad_x = rng.randint(8, 22)
    pad_y = rng.randint(6, 16)
    w = tw + 2 * pad_x
    h = th + 2 * pad_y

    bg_v = rng.randint(230, 255)
    bg = (bg_v, max(220, bg_v - rng.randint(0, 8)), max(210, bg_v - rng.randint(0, 14)))
    fg_v = rng.randint(0, 55)
    fg = (fg_v, fg_v + rng.randint(0, 15), fg_v + rng.randint(0, 30)) if rng.random() < 0.8 else (15, 25, rng.randint(110, 180))

    pil_img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(pil_img)
    draw.text((pad_x - bb[0], pad_y - bb[1]), text, font=font, fill=fg)

    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    if rng.random() < 0.45:
        img_bgr = add_notebook_grid_or_shadow(img_bgr, rng)

    if aug_pipe is not None and rng.random() < 0.30:
        try:
            aug = aug_pipe(img_bgr)
            if aug is not None and aug.ndim == 3 and aug.shape[0] > 8 and aug.shape[1] > 16:
                img_bgr = aug
        except Exception:
            pass

    # Resize height to 56px max to save disk & speed up loading
    nh = rng.randint(44, 60)
    nw = max(24, int(round(img_bgr.shape[1] * nh / max(1, img_bgr.shape[0]))))
    nw = min(640, nw)
    return cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-train", type=int, default=8000)
    parser.add_argument("--n-val", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = args.out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    allowed = load_vocab(VOCAB_PATH)
    good_vi, good_math = find_math_capable_fonts()
    syllables = [unicodedata.normalize("NFC", l.strip()) for l in SYLLABLES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    syllables = [s for s in syllables if all(c in allowed for c in s)]
    gold_sents = load_gold_sentences(allowed)

    aug_pipe = None
    if HAS_AUGRAPHY:
        aug_pipe = AugraphyPipeline(
            ink_phase=[InkBleed(intensity_range=(0.05, 0.25), p=0.4)],
            paper_phase=[NoiseTexturize(sigma_range=(2, 6), turbulence_range=(2, 4), p=0.4)],
            post_phase=[
                LightingGradient(p=0.35),
                Brightness(brightness_range=(0.85, 1.15), p=0.4),
            ],
        )

    print(f"[SynthV2] vi_fonts={len(good_vi)}, math_fonts={len(good_math)}, augraphy={HAS_AUGRAPHY}, gold_sents={len(gold_sents)}", flush=True)

    def gen_split(n: int, prefix: str):
        recs = []
        for i in range(n):
            r = rng.random()
            if r < 0.40:
                text = make_math_line(rng, allowed)
                font_p = rng.choice(good_math)
                src = "synth_v2_math"
            elif r < 0.70 and gold_sents:
                text = rng.choice(gold_sents)
                font_p = rng.choice(good_vi)
                src = "synth_v2_gold"
            else:
                k = rng.randint(3, 8)
                words = [rng.choice(syllables) for _ in range(k)]
                if rng.random() < 0.3:
                    words[0] = words[0].capitalize()
                if rng.random() < 0.25:
                    words.insert(rng.randint(0, len(words)), str(rng.randint(1, 2026)))
                text = " ".join(words)
                font_p = rng.choice(good_vi)
                src = "synth_v2_syl"

            if not text or len(text) > 90 or any(c not in allowed for c in text):
                continue
            img = render_line(text, font_p, rng, aug_pipe)
            out_p = img_dir / f"{prefix}_{i:05d}.png"
            cv2.imwrite(str(out_p), img)
            recs.append({"image": str(out_p), "text": text, "source": src})
        return recs

    train_recs = gen_split(args.n_train, "tr")
    val_recs = gen_split(args.n_val, "va")

    (args.out_dir / "train_synth_v2.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_recs) + "\n", encoding="utf-8"
    )
    (args.out_dir / "val_synth_v2.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_recs) + "\n", encoding="utf-8"
    )
    print(f"DONE SynthV2: train={len(train_recs)}, val={len(val_recs)}", flush=True)


if __name__ == "__main__":
    main()
