#!/usr/bin/env python3
"""
Huấn luyện Flash OCR v4.2 (FlashRepSVTRv42 + SGM training-only + Vocab 270 ký tự) trên CPU theo chặng.
- Warm-start trực tiếp từ flash_v4.1_best.pt (giữ nguyên 100% 230 ký tự cũ, học thêm 40 ký hiệu Toán/Lý/Hóa).
- Bổ sung SGM Auxiliary CTC Loss (0.12 * (L_l2r + L_r2l)) giúp học ngữ cảnh dấu thanh & chữ viết tay.
- Hỗ trợ đa nguồn dữ liệu (Toán 11, VNOnDB, UIT-HWDB, VietHTR s1+s2, Real Printed, Synth v2 Augraphy).
"""

import argparse
import copy
import json
import math
import random
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

FLASH_V4_DIR = Path(__file__).resolve().parent.parent / "flash_v4"
if str(FLASH_V4_DIR) not in sys.path:
    sys.path.insert(0, str(FLASH_V4_DIR))

from dataset import FlashLineDataset, Vocab, collate_flash_batch
from train import ModelEMA, compute_metrics, parse_manifest_specs, set_seed
from model_v42 import FlashRepSVTRv42


REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
DEFAULT_VOCAB = REPO_ROOT / "05-models/flash_v4.2_vocab.txt"
DEFAULT_V41_CKPT = Path("/home/antigravity/flash_v4_train/export/flash_v4.1_best.pt")
DEFAULT_RUN_DIR = Path("/home/antigravity/flash_v4_train/runs/flash_v4_2")


@torch.no_grad()
def evaluate_v42(model: nn.Module, loader: DataLoader, vocab: Vocab, max_batches: int = 0):
    model.eval()
    preds: List[str] = []
    refs: List[str] = []
    for b_idx, batch in enumerate(loader):
        if max_batches > 0 and b_idx >= max_batches:
            break
        logits = model(batch["images"], return_sgm=False)
        arg = logits.argmax(dim=-1)
        for i in range(arg.shape[1]):
            t_valid = max(1, int(batch["valid_widths"][i].item()) // 8)
            preds.append(vocab.decode_ctc_greedy(arg[:t_valid, i].tolist()))
        refs.extend(batch["texts"])
    return compute_metrics(preds, refs), list(zip(refs[:3], preds[:3]))


def build_optimizer_v42(model: FlashRepSVTRv42, lr: float, weight_decay: float, backbone_lr_mult: float, neck_lr_mult: float):
    groups = [
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": lr * backbone_lr_mult, "name": "encoder"},
        {"params": [p for p in model.svtr_encoder.parameters() if p.requires_grad], "lr": lr * neck_lr_mult, "name": "svtr_encoder"},
        {"params": [p for p in model.fc.parameters() if p.requires_grad], "lr": lr, "name": "fc"},
    ]
    if model.sgm is not None:
        groups.append({"params": [p for p in model.sgm.parameters() if p.requires_grad], "lr": lr, "name": "sgm"})
    groups = [g for g in groups if len(g["params"]) > 0]
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)


def main():
    parser = argparse.ArgumentParser(description="Train Flash v4.2 (RepSVTR + SGM, 270 vocab) on CPU")
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--init-v41", type=Path, default=DEFAULT_V41_CKPT)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--resume", type=Path, default=None)

    parser.add_argument("--train-manifests", nargs="+", required=True)
    parser.add_argument("--val-toan11", type=Path, default=Path("/home/antigravity/flash_v4_train/dataset/toan11/val_toan11.jsonl"))
    parser.add_argument("--val-hw", nargs="*", default=[
        "/home/antigravity/flash_v4_train/dataset/viethtr/val_viethtr.jsonl",
        "/home/antigravity/flash_v4_train/dataset_v42/vnondb/val_vnondb.jsonl",
        "/home/antigravity/flash_v4_train/dataset_v42/uit_hwdb/val_uit.jsonl",
    ])
    parser.add_argument("--val-math", type=Path, default=Path("/home/antigravity/flash_v4_train/dataset_v42/synth_v2/val_synth_v2.jsonl"))

    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-steps-per-run", type=int, default=0)
    parser.add_argument("--max-minutes", type=float, default=7.0)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.35)
    parser.add_argument("--neck-lr-mult", type=float, default=0.6)
    parser.add_argument("--sgm-weight", type=float, default=0.12)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--total-steps", type=int, default=1800)
    parser.add_argument("--aug-strength", type=float, default=0.75)
    parser.add_argument("--max-w", type=int, default=448)
    parser.add_argument("--val-max-batches", type=int, default=15)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=80)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    vocab = Vocab(args.vocab)
    train_specs = parse_manifest_specs(args.train_manifests)
    train_ds = FlashLineDataset(train_specs, vocab=vocab, img_h=48, max_w=args.max_w, augment=True, aug_strength=args.aug_strength, seed=args.seed)

    val_toan11_ds = FlashLineDataset([(args.val_toan11, 1.0)], vocab=vocab, img_h=48, max_w=1024, augment=False)
    val_hw_specs = [(Path(p), 0.3) for p in args.val_hw if Path(p).exists()]
    val_hw_ds = FlashLineDataset(val_hw_specs, vocab=vocab, img_h=48, max_w=1024, augment=False, seed=42)
    val_math_ds = FlashLineDataset([(args.val_math, 0.5)], vocab=vocab, img_h=48, max_w=1024, augment=False, seed=42) if args.val_math.exists() else None

    print(
        f"[Init v4.2] vocab={len(vocab)} | train={len(train_ds)} | "
        f"val_toan11={len(val_toan11_ds)} | val_hw={len(val_hw_ds)} | val_math={len(val_math_ds) if val_math_ds else 0}",
        flush=True,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_flash_batch, drop_last=True)
    val_toan11_loader = DataLoader(val_toan11_ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_flash_batch)
    val_hw_loader = DataLoader(val_hw_ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_flash_batch) if len(val_hw_ds) > 0 else None
    val_math_loader = DataLoader(val_math_ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_flash_batch) if val_math_ds and len(val_math_ds) > 0 else None

    model = FlashRepSVTRv42(num_classes=len(vocab), use_sgm=(args.sgm_weight > 0), drop_rate=0.1, attn_drop_rate=0.1)
    start_epoch = 0
    global_step = 0
    best_cer = 999.0

    if args.resume and args.resume.exists():
        ckpt = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        start_epoch = ckpt.get("epoch", 0)
        global_step = ckpt.get("global_step", 0)
        best_cer = ckpt.get("best_cer", 999.0)
        print(f"[Resume] Loaded {args.resume} (step={global_step}, best_cer={best_cer:.2f}%)", flush=True)
    elif args.init_v41 and args.init_v41.exists():
        model.load_from_v41_checkpoint(args.init_v41, use_ema=True, verbose=True)

    optimizer = build_optimizer_v42(model, args.lr, args.weight_decay, args.backbone_lr_mult, args.neck_lr_mult)
    ema = ModelEMA(model, decay=0.995)

    if args.resume and args.resume.exists():
        ckpt = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        if "ema_state_dict" in ckpt:
            ema.shadow = ckpt["ema_state_dict"]
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception as e:
                print(f"[Resume] Optimizer skipped: {e}", flush=True)

    ctc_loss_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    def update_lr(step: int):
        if step < args.warmup_steps:
            scale = float(step + 1) / float(max(1, args.warmup_steps))
        else:
            prog = min(1.0, float(step - args.warmup_steps) / float(max(1, args.total_steps - args.warmup_steps)))
            scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            name = g.get("name", "fc")
            mult = args.backbone_lr_mult if name == "encoder" else (args.neck_lr_mult if name == "svtr_encoder" else 1.0)
            g["lr"] = args.lr * mult * scale

    def save_ckpt(path: Path, ep: int, st: int, bcer: float, metrics: Dict):
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.shadow,
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": ep,
                "global_step": st,
                "best_cer": bcer,
                "metrics": metrics,
                "num_classes": len(vocab),
                "img_h": 48,
                "arch": "FlashRepSVTRv42",
            },
            str(path),
        )

    t_start = time.time()
    max_sec = args.max_minutes * 60.0
    steps_this_run = 0
    stop_early = False

    for epoch in range(start_epoch, args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        loss_n = 0
        t_log = time.time()

        for b_idx, batch in enumerate(train_loader):
            images = batch["images"]
            targets = batch["targets"]
            target_lengths = batch["target_lengths"]
            input_lengths = torch.clamp(batch["valid_widths"] // 8, min=1)

            if args.sgm_weight > 0 and model.sgm is not None:
                logits, l2r, r2l = model(images, return_sgm=True)
                T = logits.shape[0]
                in_len = torch.clamp(input_lengths, max=T)
                loss_ctc = ctc_loss_fn(logits.log_softmax(dim=-1), targets, in_len, target_lengths)
                loss_sgm = 0.5 * (
                    ctc_loss_fn(l2r.log_softmax(dim=-1), targets, in_len, target_lengths)
                    + ctc_loss_fn(r2l.log_softmax(dim=-1), targets, in_len, target_lengths)
                )
                loss = loss_ctc + args.sgm_weight * loss_sgm
            else:
                logits = model(images, return_sgm=False)
                T = logits.shape[0]
                in_len = torch.clamp(input_lengths, max=T)
                loss = ctc_loss_fn(logits.log_softmax(dim=-1), targets, in_len, target_lengths)

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            (loss / args.grad_accum).backward()
            run_loss += float(loss.item())
            loss_n += 1

            if (b_idx + 1) % args.grad_accum == 0:
                update_lr(global_step)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                ema.update(model, global_step)
                steps_this_run += 1

                if global_step % args.log_every == 0:
                    dt = time.time() - t_log
                    print(
                        f"Ep {epoch+1} | step={global_step} | loss={run_loss/max(1,loss_n):.4f} | "
                        f"lr={optimizer.param_groups[-1]['lr']:.2e} | {dt/args.log_every:.2f}s/step | "
                        f"elapsed={(time.time()-t_start)/60:.1f}m",
                        flush=True,
                    )
                    run_loss = 0.0
                    loss_n = 0
                    t_log = time.time()

                if args.save_every > 0 and global_step % args.save_every == 0:
                    save_ckpt(args.run_dir / "checkpoint_last.pt", epoch, global_step, best_cer, {})

                if args.max_steps_per_run > 0 and steps_this_run >= args.max_steps_per_run:
                    stop_early = True
                    break
                if (time.time() - t_start) >= max_sec:
                    stop_early = True
                    break

        eval_model = copy.deepcopy(model)
        ema.load_into(eval_model)
        m_t11, s_t11 = evaluate_v42(eval_model, val_toan11_loader, vocab, max_batches=args.val_max_batches)
        m_hw, s_hw = evaluate_v42(eval_model, val_hw_loader, vocab, max_batches=args.val_max_batches) if val_hw_loader else ({}, [])
        m_math, _ = evaluate_v42(eval_model, val_math_loader, vocab, max_batches=10) if val_math_loader else ({}, [])

        # Weighted combined CER: 45% Toán 11 + 40% Handwriting + 15% Synth Math
        parts = [(0.45, m_t11["cer"])]
        if m_hw:
            parts.append((0.40, m_hw["cer"]))
        if m_math:
            parts.append((0.15, m_math["cer"]))
        wsum = sum(w for w, _ in parts)
        combined = round(sum(w * v for w, v in parts) / wsum, 2)

        rec = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "val_toan11": m_t11,
            "val_hw": m_hw,
            "val_math": m_math,
            "combined_cer": combined,
            "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        }
        print("[VAL v4.2]", json.dumps(rec, ensure_ascii=False), flush=True)
        for tag, smps in [("T11", s_t11[:2]), ("HW", s_hw[:2])]:
            for ref, pred in smps:
                print(f"  [{tag}] REF : {ref}", flush=True)
                print(f"  [{tag}] PRED: {pred}", flush=True)

        with (args.run_dir / "train_history.jsonl").open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        next_ep = epoch if stop_early else epoch + 1
        if combined < best_cer:
            best_cer = combined
            save_ckpt(args.run_dir / "checkpoint_best.pt", next_ep, global_step, best_cer, rec)
            print(f"[BEST v4.2] Saved checkpoint_best.pt (combined_cer={best_cer:.2f}%)", flush=True)
        save_ckpt(args.run_dir / "checkpoint_last.pt", next_ep, global_step, best_cer, rec)

        if stop_early:
            break


if __name__ == "__main__":
    main()
