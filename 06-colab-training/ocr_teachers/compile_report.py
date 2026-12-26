#!/usr/bin/env python3
"""Compile audit summary markdown report for any page range."""
import argparse
import json
from pathlib import Path

MODELS = ["LightOnOCR-3-4B", "PaddleOCR-VL-1.8", "Xiaomi-OCR-0", "OXR-1.0"]
JSONL_MAP = {
    "LightOnOCR-3-4B": "lightonocr_3_4b.jsonl",
    "PaddleOCR-VL-1.8": "paddleocr_vl_1.8.jsonl",
    "Xiaomi-OCR-0": "xiaomi_ocr_0.jsonl",
    "OXR-1.0": "oxr_1.0.jsonl",
}


def as_count(val) -> int:
    if isinstance(val, list):
        return len(val)
    if isinstance(val, (int, float)):
        return int(val)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    scores = {m: [] for m in MODELS}
    wins = {m: 0 for m in MODELS}
    diac = {m: 0 for m in MODELS}
    latex = {m: 0 for m in MODELS}
    gold_fixes = 0
    rows = []

    for i in range(args.start, args.end + 1):
        p = Path(f"/home/antigravity/ocr_teachers/audit/{i:04d}.json")
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        gold_fixes += len(d.get("gold_fixes_applied", []))
        bm = d.get("best_model", "")
        if bm in wins:
            wins[bm] += 1
        row = {"page": f"{i:04d}.png", "best": bm}
        for m in MODELS:
            md = d["models"][m]
            sc = float(md["score_10"])
            scores[m].append(sc)
            diac[m] += as_count(md.get("diacritic_errors", 0))
            latex[m] += as_count(md.get("latex_errors", 0))
            row[m] = sc
        rows.append(row)

    times = {m: [] for m in MODELS}
    cjks = {m: 0 for m in MODELS}
    start_img, end_img = f"{args.start:04d}.png", f"{args.end:04d}.png"
    for m, fn in JSONL_MAP.items():
        fp = Path("/home/antigravity/ocr_teachers/outputs") / fn
        if not fp.exists():
            continue
        seen = {}
        for l in fp.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            o = json.loads(l)
            if start_img <= o["image"] <= end_img and not o.get("error"):
                seen[o["image"]] = o
        for o in seen.values():
            times[m].append(float(o.get("elapsed_sec", 0)))
            cjks[m] += int(o.get("cjk_count", 0))

    n_pages = len(rows)
    lines = [
        f"# {args.title}",
        "",
        f"- **Số trang đã audit:** {n_pages}/{args.end - args.start + 1} (`{start_img}`–`{end_img}`)",
        f"- **Số lỗi cần sửa ở đáp án chuẩn sau kiểm tra 2 vòng:** {gold_fixes}",
        "",
        "| Xếp hạng | Model | Điểm TB (/10) | Số trang tốt nhất | Tổng lỗi dấu TV | Tổng lỗi LaTeX | Ký tự CJK | Thời gian TB/trang |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    ranked = sorted(MODELS, key=lambda m: sum(scores[m]) / max(len(scores[m]), 1), reverse=True)
    for idx, m in enumerate(ranked, 1):
        avg_sc = sum(scores[m]) / max(len(scores[m]), 1)
        avg_t = sum(times[m]) / max(len(times[m]), 1)
        lines.append(
            f"| {idx} | **{m}** | **{avg_sc:.2f}** | {wins[m]}/{n_pages} | {diac[m]} | {latex[m]} | {cjks[m]} | {avg_t:.1f}s |"
        )

    lines += [
        "",
        "## Bảng điểm chi tiết từng trang",
        "",
        "| Trang | LightOnOCR-3-4B | PaddleOCR-VL-1.8 | Xiaomi-OCR-0 | OXR-1.0 | Tốt nhất |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['page']}` | {r['LightOnOCR-3-4B']:.1f} | {r['PaddleOCR-VL-1.8']:.1f} | {r['Xiaomi-OCR-0']:.1f} | {r['OXR-1.0']:.1f} | {r['best']} |"
        )

    report = "\n".join(lines) + "\n"
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
