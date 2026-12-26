#!/usr/bin/env python3
"""
Huấn luyện Flash OCR v4.3 (T=W/4, SGM, Length-Bucketed Sampler, Stroke Enhancement) trên CPU.
- Hỗ trợ chạy liên tục qua nhiều chặng với --resume & tự động lưu checkpoint_best.pt theo điểm đa miền.
"""

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

FLASH_V4_DIR = Path(__file__).resolve().parent.parent / "flash_v4"
FLASH_V42_DIR = Path(__file__).resolve().parent.parent / "flash_v4_2"
FLASH_V43_DIR = Path(__file__).resolve().parent
for p in (FLASH_V4_DIR, FLASH_V42_DIR, FLASH_V43_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dataset import Vocab
from train import ModelEMA, compute_metrics, parse_manifest_specs, set_seed
from dataset_v43 import FlashLineDatasetV43, LengthBucketBatchSampler, collate_v43_batch
from model_v43 import FlashRepSVTRv43


REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
DEFAULT_VOCAB = REPO_ROOT / "05-models/flash_v4.2_vocab.txt"
DEFAULT_V42_CKPT = Path("/home/antigravity/flash_v4_train/export/flash_v4.2_best.pt")
DEFAULT_RUN_DIR = Path("/home/antigravity/flash_v4_train/runs/flash_v4_3")


@torch.no_grad()
def evaluate_v43(model: nn.Module, loader: DataLoader, vocab: Vocab, max_batches: int = 0):
    model.eval()
    preds: List[str] = []
    refs: List[str] = []
    for b_idx, batch in enumerate(loader):
        if max_batches > 0 and b_idx >= max_batches:
            break
        logits = model(batch["images"], return_sgm=False)
        arg = logits.argmax(dim=-1)
        for i in range(arg.shape[1]):
            t_valid = max(1, int(batch["valid_widths"][i].item()) // 4)
            preds.append(vocab.decode_ctc_greedy(arg[:t_valid, i].tolist()))
        refs.extend(batch["texts"])
    return compute_metrics(preds, refs), list(zip(refs[:2], preds[:2]))


def build_optimizer_v43(model: FlashRepSVTRv43, lr: float, weight_decay: float, backbone_lr_mult: float, neck_lr_mult: float):
    groups = [
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": lr * backbone_lr_mult, "name": "encoder"},
        {"params": [p for p in model.svtr_encoder.parameters() if p.requires_grad], "lr": lr * neck_lr_mult, "name": "svtr_encoder"},
        {"params": [p for p in model.fc.parameters() if p.requires_grad], "lr": lr, "name": "fc"},
    ]
    if model.sgm is not None:
        groups.append({"params": [p for p in model.sgm.parameters() if p.requires_grad], "lr": lr, "name": "sgm"})
    return torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, weight_decay=weight_decay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--init-v42", type=Path, default=DEFAULT_V42_CKPT)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--train-manifests", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--max-minutes", type=float, default=7.5)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.45)
    parser.add_argument("--neck-lr-mult", type=float, default=0.75)
    parser.add_argument("--sgm-weight", type=float, default=0.10)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--total-steps", type=int, default=3200)
    parser.add_argument("--aug-strength", type=float, default=0.55)
    parser.add_argument("--max-w", type=int, default=896)
    parser.add_argument("--val-every", type=int, default=150)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    vocab = Vocab(args.vocab)

    train_specs = parse_manifest_specs(args.train_manifests)
    train_ds = FlashLineDatasetV43(train_specs, vocab=vocab, img_h=48, max_w=args.max_w, augment=True, aug_strength=args.aug_strength, seed=args.seed)
    bucket_sampler = LengthBucketBatchSampler([s["est_len"] for s in train_ds.samples], batch_size=args.batch_size, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_sampler=bucket_sampler, num_workers=0, collate_fn=collate_v43_batch)

    val_sets = {
        "toan11": Path("/home/antigravity/flash_v4_train/dataset/toan11/val_toan11.jsonl"),
        "viethtr": Path("/home/antigravity/flash_v4_train/dataset/viethtr/val_viethtr.jsonl"),
        "vnondb": Path("/home/antigravity/flash_v4_train/dataset_v42/vnondb/val_vnondb.jsonl"),
        "uit": Path("/home/antigravity/flash_v4_train/dataset_v42/uit_hwdb/val_uit.jsonl"),
        "math": Path("/home/antigravity/flash_v4_train/dataset_v42/synth_v2/val_synth_v2.jsonl"),
    }
    val_loaders = {}
    for k, p in val_sets.items():
        if p.exists():
            frac = 0.5 if k in ("toan11", "math") else 0.35
            ds = FlashLineDatasetV43([(p, frac)], vocab=vocab, img_h=48, max_w=1024, augment=False, seed=42)
            val_loaders[k] = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_v43_batch)

    model = FlashRepSVTRv43(num_classes=len(vocab), use_sgm=(args.sgm_weight > 0), drop_rate=0.1, attn_drop_rate=0.1)
    global_step = 0
    best_cer = 999.0

    if args.resume and args.resume.exists():
        ckpt = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        global_step = ckpt.get("global_step", 0)
        best_cer = ckpt.get("best_cer", 999.0)
        print(f"[Resume v4.3] step={global_step} best_cer={best_cer:.2f}%", flush=True)
    elif args.init_v42 and args.init_v42.exists():
        model.load_from_v42_checkpoint(args.init_v42, use_ema=True, verbose=True)

    optimizer = build_optimizer_v43(model, args.lr, args.weight_decay, args.backbone_lr_mult, args.neck_lr_mult)
    ema = ModelEMA(model, decay=0.995)

    if args.resume and args.resume.exists():
        ckpt = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        if "ema_state_dict" in ckpt:
            ema.shadow = ckpt["ema_state_dict"]
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception:
                pass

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

    def save_ckpt(path: Path, st: int, bcer: float, metrics: Dict):
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.shadow,
                "optimizer_state_dict": optimizer.state_dict(),
                "global_step": st,
                "best_cer": bcer,
                "metrics": metrics,
                "num_classes": len(vocab),
                "img_h": 48,
                "stride_w": 4,
                "arch": "FlashRepSVTRv43",
            },
            str(path),
        )

    def run_full_val():
        nonlocal best_cer
        eval_m = copy.deepcopy(model)
        ema.load_into(eval_m)
        res = {}
        for k, ld in val_loaders.items():
            m, _ = evaluate_v43(eval_m, ld, vocab, max_batches=12)
            res[k] = m
        weights = {"toan11": 0.25, "viethtr": 0.20, "vnondb": 0.25, "uit": 0.20, "math": 0.10}
        wsum = sum(weights[k] for k in res if k in weights)
        comb = round(sum(weights[k] * res[k]["cer"] for k in res if k in weights) / max(1e-6, wsum), 2)
        rec = {"step": global_step, "combined_cer": comb, **{k: v["cer"] for k, v in res.items()}, "dia_t11": res.get("toan11", {}).get("dia_err", 0), "dia_hw": res.get("viethtr", {}).get("dia_err", 0)}
        print("[VAL v4.3]", json.dumps(rec, ensure_ascii=False), flush=True)
        with (args.run_dir / "train_history.jsonl").open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if comb < best_cer:
            best_cer = comb
            save_ckpt(args.run_dir / "checkpoint_best.pt", global_step, best_cer, rec)
            print(f"[BEST v4.3] step={global_step} combined_cer={best_cer:.2f}%", flush=True)
        save_ckpt(args.run_dir / "checkpoint_last.pt", global_step, best_cer, rec)
        return rec

    print(f"[Train v4.3] samples={len(train_ds)} | start_step={global_step} | max_steps={args.max_steps} | budget={args.max_minutes}m", flush=True)
    t0 = time.time()
    max_sec = args.max_minutes * 60.0
    run_loss, loss_n = 0.0, 0
    t_log = time.time()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    while global_step < args.max_steps and (time.time() - t0) < max_sec:
        for b_idx, batch in enumerate(train_loader):
            images = batch["images"]
            targets = batch["targets"]
            target_lengths = batch["target_lengths"]
            input_lengths = torch.clamp(batch["valid_widths"] // 4, min=1)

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

                if global_step % args.log_every == 0:
                    dt = time.time() - t_log
                    print(
                        f"step={global_step} | loss={run_loss/max(1,loss_n):.4f} | "
                        f"lr={optimizer.param_groups[-1]['lr']:.2e} | {dt/args.log_every:.2f}s/step | "
                        f"{(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )
                    run_loss, loss_n = 0.0, 0
                    t_log = time.time()

                if args.val_every > 0 and global_step % args.val_every == 0:
                    run_full_val()
                    model.train()

                if global_step >= args.max_steps or (time.time() - t0) >= max_sec:
                    break

    run_full_val()


if __name__ == "__main__":
    main()
