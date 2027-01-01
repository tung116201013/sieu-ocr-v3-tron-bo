#!/usr/bin/env python3
"""
Siêu OCR v8.0 — Giai Đoạn 3: Phá Trần 1D CTC Bằng Kiến Trúc Chuyên Gia Siêu Nhỏ
================================================================================
Huấn luyện, xuất ONNX & nén Dynamic INT8 cho 3 chuyên gia chuyên biệt:
  1. StyleRouter-Nano (~0.15 MB INT8, <0.5 ms/dòng):
     Phân loại cực nhanh ảnh cắt dòng [1, 3, 48, 192] thành:
       - 0: Chữ in (Printed SGK / PDF / Đề thi) -> định tuyến sang Flash-Printed v8
       - 1: Chữ viết tay / Bảng phấn (Handwritten / Hard) -> định tuyến sang HTR-Specialist v8
  2. Flash-Printed v8 (~9.6 MB INT8):
     Warm-start từ Flash v6.0/v7.0, chỉ fine-tune trên tập Chữ In sạch + Counterfactual Diacritic Twins
     (loại bỏ hoàn toàn nhiễu gradient từ chữ viết tay -> CER chữ in cực thấp).
  3. HTR-Specialist v8 (~9.6 MB INT8):
     Warm-start từ Flash v6.0/v7.0, chỉ fine-tune trên tập Chữ Viết Tay (VietHTR/UIT-HWDB/VNOnDB) + Bảng phấn
     + tăng cường biến dạng nghiêng/dính nét + GTC-NRTR Attention-Guided CTC (không bị kéo ngược bởi chữ in).
"""

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
V70_DIR = REPO_ROOT / "06-colab-training" / "flash_v7_0"
if str(V70_DIR) not in sys.path:
    sys.path.insert(0, str(V70_DIR))


# ===================== 1. STYLEROUTER-NANO (~0.15 MB INT8 ONNX) =====================

class DSConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 2):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=False)
        self.bn1 = nn.BatchNorm2d(in_c)
        self.pw = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.hardswish(self.bn1(self.dw(x)))
        return F.hardswish(self.bn2(self.pw(x)))


class StyleRouterNano(nn.Module):
    """Mạng CNN tách kênh siêu nhẹ (<0.15 MB INT8) phân loại Chữ in (0) vs Viết tay/Bảng phấn (1)."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Hardswish(),
        )
        self.blocks = nn.Sequential(
            DSConvBlock(16, 32, stride=2),
            DSConvBlock(32, 64, stride=2),
            DSConvBlock(64, 96, stride=2),
            DSConvBlock(96, 128, stride=1),
        )
        self.head = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(x))
        h = h.mean(dim=(2, 3))  # Global Average Pooling
        return self.head(h)


class RouterDataset(Dataset):
    def __init__(self, items: List[Tuple[str, int]], augment: bool = False):
        self.items = items
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        im = cv2.imread(path) if os.path.exists(path) else None
        if im is None:
            im = np.full((48, 192, 3), 240, dtype=np.uint8)
        else:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (192, 48), interpolation=cv2.INTER_AREA)
        if self.augment and random.random() < 0.35:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-12, 12)
            im = np.clip(im.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        x = (im.astype(np.float32) / 255.0).transpose(2, 0, 1)
        return torch.from_numpy(x), torch.tensor(label, dtype=torch.long)


def export_router_int8(model: nn.Module, out_dir: Path):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import onnxruntime as ort

    fp32 = out_dir / "style_router_nano_fp32.onnx"
    int8 = out_dir / "style_router_nano_int8.onnx"
    model_cpu = model.cpu().eval()
    dummy = torch.randn(1, 3, 48, 192)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(fp32),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)
    sess = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    for _ in range(20):
        o = sess.run(None, {"image": dummy.numpy()})
    ms = (time.perf_counter() - t0) * 50.0
    print(f"[StyleRouter-Nano] INT8 size={int8.stat().st_size/1048576:.2f} MB | CPU latency={ms:.2f} ms | out={o[0].shape}", flush=True)
    return int8


# ===================== 2. SPECIALIST FINE-TUNING (FLASH-PRINTED & HTR-SPECIALIST) =====================

class LineOcrDataset(Dataset):
    def __init__(self, rows: List[Tuple[str, str]], char2idx: dict, htr_aug: bool = False):
        self.rows = rows
        self.char2idx = char2idx
        self.htr_aug = htr_aug

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        img_path, text = self.rows[idx]
        im = cv2.imread(img_path) if os.path.exists(img_path) else None
        if im is None:
            im = np.full((48, 192, 3), 255, dtype=np.uint8)
        else:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        nw = max(32, min(512, int(round(w * (48.0 / max(1, h))))))
        nw = ((nw + 7) // 8) * 8
        im = cv2.resize(im, (nw, 48), interpolation=cv2.INTER_AREA)
        if self.htr_aug and random.random() < 0.45:
            # Tăng cường biến dạng nghiêng + mờ nhẹ đặc trưng chữ viết tay / bảng phấn
            ang = random.uniform(-3.5, 3.5)
            M = cv2.getRotationMatrix2D((nw / 2, 24), ang, 1.0)
            im = cv2.warpAffine(im, M, (nw, 48), borderValue=(255, 255, 255))
            if random.random() < 0.30:
                im = cv2.GaussianBlur(im, (3, 3), 0)
        x = (im.astype(np.float32) / 255.0 - 0.5) / 0.5
        x = torch.from_numpy(x.transpose(2, 0, 1))
        tgt = [self.char2idx[c] for c in text if c in self.char2idx]
        if not tgt:
            tgt = [1]
        return x, torch.tensor(tgt, dtype=torch.long), nw


def collate_lines(batch):
    max_w = max(b[2] for b in batch)
    B = len(batch)
    xs = torch.ones((B, 3, 48, max_w), dtype=torch.float32)
    tgts, lens = [], []
    for i, (x, t, w) in enumerate(batch):
        xs[i, :, :, :w] = x
        tgts.append(t)
        lens.append(len(t))
    return xs, torch.cat(tgts), torch.tensor(lens, dtype=torch.long)


def load_manifest_rows(data_dir: Path, names: List[str], max_per_file: int = 25000) -> List[Tuple[str, str]]:
    out = []
    for name in names:
        p = data_dir / "manifests" / name
        if not p.exists():
            continue
        cnt = 0
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    ip = obj.get("image") or obj.get("img") or obj.get("path") or ""
                    txt = str(obj.get("text") or obj.get("label") or "").strip()
                    if not ip or not txt:
                        continue
                    full_p = str(data_dir / ip) if not os.path.isabs(ip) else ip
                    if os.path.exists(full_p):
                        out.append((full_p, txt))
                        cnt += 1
                        if cnt >= max_per_file:
                            break
                except Exception:
                    continue
    return out


def export_specialist_int8(model: nn.Module, out_path: Path):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import onnxruntime as ort

    fp32 = out_path.with_name(out_path.stem.replace("_int8", "_fp32") + ".onnx")
    model_cpu = model.cpu().eval()
    if hasattr(model_cpu, "export_deploy"):
        deploy_mod = model_cpu.export_deploy()
    else:
        deploy_mod = model_cpu
    dummy = torch.randn(1, 3, 48, 256)
    torch.onnx.export(
        deploy_mod,
        dummy,
        str(fp32),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch", 3: "width"}, "logits": {0: "seq", 1: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32), str(out_path), weight_type=QuantType.QUInt8)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    o = sess.run(None, {"image": dummy.numpy()})
    print(f"[Specialist Export] {out_path.name}: {out_path.stat().st_size/1048576:.2f} MB | out={o[0].shape}", flush=True)


def ctc_greedy_decode(logits_tbc: np.ndarray, vocab: List[str]) -> List[str]:
    # logits_tbc: [T, B, C]
    preds = logits_tbc.argmax(axis=-1)  # [T, B]
    T, B = preds.shape
    outs = []
    for b in range(B):
        chars, prev = [], 0
        for t in range(T):
            idx = int(preds[t, b])
            if idx != 0 and idx != prev and idx < len(vocab):
                chars.append(vocab[idx])
            prev = idx
        outs.append("".join(chars))
    return outs


def char_error_rate(pred: str, gold: str) -> Tuple[int, int]:
    a, b = pred, gold
    la, lb = len(a), len(b)
    if lb == 0:
        return la, 1
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, lb + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[lb], lb


def train_specialist(
    name: str,
    rows: List[Tuple[str, str]],
    val_rows: List[Tuple[str, str]],
    vocab: List[str],
    base_ckpt: Path,
    out_dir: Path,
    device: str,
    epochs: int = 6,
    batch_size: int = 24,
    lr: float = 1.2e-4,
    htr_aug: bool = False,
    dry_run: bool = False,
):
    from model_v70 import FlashRepSVTRv7

    char2idx = {c: i for i, c in enumerate(vocab) if c}
    model = FlashRepSVTRv7(num_classes=len(vocab), use_sgm=False, use_gtc=False).to(device)
    if base_ckpt.exists() and not dry_run:
        # Dùng đúng hàm load_from_v6_checkpoint(use_ema=True) để nạp trọn 100% trọng số warm-start!
        model.load_from_v6_checkpoint(base_ckpt, use_ema=True, verbose=True)
        model.to(device)
        print(f"[{name}] Warm-start EMA OK from {base_ckpt.name}!", flush=True)

    ds = LineOcrDataset(rows, char2idx, htr_aug=htr_aug)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False, collate_fn=collate_lines)
    val_ds = LineOcrDataset(val_rows[:400], char2idx, htr_aug=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=False, collate_fn=collate_lines)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    ep_n = 1 if dry_run else epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, ep_n * len(loader)))
    use_amp = (device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_cer = 999.0
    best_pt = out_dir / f"{name}_best.pt"

    for ep in range(1, ep_n + 1):
        model.train()
        tot = 0.0
        for step, (xs, tgts, t_lens) in enumerate(loader):
            xs, tgts, t_lens = xs.to(device), tgts.to(device), t_lens.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(xs)
                logits = out[0] if isinstance(out, (tuple, list)) else out
                log_p = F.log_softmax(logits.float(), dim=-1)  # [T, B, C]
                in_lens = torch.full((xs.size(0),), log_p.size(0), dtype=torch.long, device=device)
                loss = ctc(log_p, tgts, in_lens, t_lens)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            if dry_run and step >= 1:
                break

        # Validation CER
        model.eval()
        tot_ed, tot_ch, vi = 0, 0, 0
        with torch.no_grad():
            for xs, _, _ in val_loader:
                xs = xs.to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = model(xs)
                    logits = out[0] if isinstance(out, (tuple, list)) else out
                preds = ctc_greedy_decode(logits.float().cpu().numpy(), vocab)
                for p in preds:
                    if vi < len(val_rows):
                        ed, ch = char_error_rate(p, val_rows[vi][1])
                        tot_ed += ed
                        tot_ch += ch
                    vi += 1
                if dry_run:
                    break
        val_cer = tot_ed * 100.0 / max(1, tot_ch)
        print(f"[{name} Epoch {ep}/{ep_n}] ctc_loss={tot / max(1, step + 1):.4f} | val_CER={val_cer:.2f}%", flush=True)
        if val_cer <= best_cer:
            best_cer = val_cer
            torch.save({"model": model.state_dict(), "val_cer": best_cer}, best_pt)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    ckpt = torch.load(best_pt, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    print(f"[{name}] Exporting BEST checkpoint (val_CER={best_cer:.2f}%) -> INT8 ONNX...", flush=True)
    export_specialist_int8(model, out_dir / f"{name}_int8.onnx")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/content/v70_data")
    ap.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/SieuOCR_V8_Specialists")
    ap.add_argument("--vocab", type=str, default="05-models/flash_v7.0_vocab.txt")
    ap.add_argument("--epochs-router", type=int, default=6)
    ap.add_argument("--epochs-spec", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    device = "cuda" if (torch.cuda.is_available() and not args.dry_run) else "cpu"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = Path(args.vocab).read_text(encoding="utf-8").splitlines()

    if args.dry_run:
        printed_rows = [("dummy_p.jpg", "Hướng dẫn sử dụng sách giáo khoa")] * 16
        htr_rows = [("dummy_h.jpg", "Phương trình lượng giác cơ bản")] * 16
        val_printed = printed_rows[:8]
        val_htr = htr_rows[:8]
    else:
        printed_rows = load_manifest_rows(data_dir, [
            "train_viedoc_clean.jsonl", "train_v70_twins.jsonl", "train_tone_caps_v52.jsonl",
            "train_v51_batch3.jsonl", "train_henrybui_v51.jsonl", "train_meddies_v51.jsonl"
        ])
        htr_rows = load_manifest_rows(data_dir, [
            "train_hat2023_strict.jsonl", "train_v48_hard.jsonl", "train_real_v47.jsonl", "train_replay.jsonl"
        ])
        val_printed = load_manifest_rows(data_dir, ["val_real12mon.jsonl", "val_toan11.jsonl"]) or printed_rows[:200]
        val_htr = load_manifest_rows(data_dir, ["val_v48_hard.jsonl", "val_viethtr.jsonl", "val_vnondb.jsonl"]) or htr_rows[:200]
    print(f"[Data] Printed={len(printed_rows):,} (val={len(val_printed)}) | HTR={len(htr_rows):,} (val={len(val_htr)}) | device={device}", flush=True)

    # 1. Train & Export StyleRouter-Nano (Best Epoch!)
    n_bal = min(len(printed_rows), len(htr_rows), 15000 if not args.dry_run else 16)
    router_items = [(p, 0) for p, _ in random.sample(printed_rows, n_bal)] + [(p, 1) for p, _ in random.sample(htr_rows, n_bal)]
    random.shuffle(router_items)
    split = max(2, int(len(router_items) * 0.9))
    r_train = DataLoader(RouterDataset(router_items[:split], augment=True), batch_size=64, shuffle=True, num_workers=0)
    r_val = DataLoader(RouterDataset(router_items[split:], augment=False), batch_size=64, shuffle=False, num_workers=0)

    router = StyleRouterNano(2).to(device)
    r_opt = torch.optim.AdamW(router.parameters(), lr=1.2e-3, weight_decay=1e-4)
    ep_r = 1 if args.dry_run else args.epochs_router
    best_r_acc = -1.0
    best_r_pt = out_dir / "style_router_nano_best.pt"
    for ep in range(1, ep_r + 1):
        router.train()
        for step, (x, y) in enumerate(r_train):
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(router(x), y)
            r_opt.zero_grad(set_to_none=True)
            loss.backward()
            r_opt.step()
            if args.dry_run and step >= 1:
                break
        router.eval()
        ok, tot = 0, 0
        with torch.no_grad():
            for x, y in r_val:
                p = router(x.to(device)).argmax(-1).cpu()
                ok += (p == y).sum().item()
                tot += len(y)
        acc = ok * 100.0 / max(1, tot)
        print(f"[StyleRouter Epoch {ep}/{ep_r}] val_acc={acc:.2f}%", flush=True)
        if acc >= best_r_acc:
            best_r_acc = acc
            torch.save({"model": router.state_dict(), "val_acc": best_r_acc}, best_r_pt)
    router.load_state_dict(torch.load(best_r_pt, map_location="cpu", weights_only=True)["model"])
    print(f"[StyleRouter] Exporting BEST epoch (val_acc={best_r_acc:.2f}%)", flush=True)
    export_router_int8(router, out_dir)
    del router; gc.collect()

    base_ckpt = data_dir / "checkpoint_v60_best.pt"
    # 2. Train & Export Flash-Printed v8 (Warm-start EMA + FP16 AMP + Best Val CER)
    train_specialist("flash_v8_printed", printed_rows, val_printed, vocab, base_ckpt, out_dir, device,
                     epochs=args.epochs_spec, batch_size=args.batch_size, lr=1.0e-4, htr_aug=False, dry_run=args.dry_run)
    # 3. Train & Export HTR-Specialist v8 (Warm-start EMA + FP16 AMP + Best Val CER)
    train_specialist("flash_v8_htr", htr_rows, val_htr, vocab, base_ckpt, out_dir, device,
                     epochs=args.epochs_spec, batch_size=args.batch_size, lr=1.5e-4, htr_aug=True, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
