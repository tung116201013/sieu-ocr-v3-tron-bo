#!/usr/bin/env python3
"""
Huấn luyện Flash OCR v4.4 (Warm-start 100% từ Flash v4.3 best, T=W/4, SGM,
tiền xử lý chuẩn v4.4 + augment vở ô ly / cắt dòng sát / bóng điện thoại).
"""

import argparse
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
FLASH_V43_DIR = Path(__file__).resolve().parent.parent / "flash_v4_3"
FLASH_V44_DIR = Path(__file__).resolve().parent
for p in (FLASH_V4_DIR, FLASH_V42_DIR, FLASH_V43_DIR, FLASH_V44_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dataset import Vocab
from train import ModelEMA, compute_metrics, parse_manifest_specs, set_seed
from model_v43 import FlashRepSVTRv43
from train_v43 import build_optimizer_v43, evaluate_v43
from dataset_v44 import FlashLineDatasetV44, LengthBucketBatchSampler, collate_v43_batch

REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
DEFAULT_VOCAB = REPO_ROOT / "05-models/flash_v4.3_vocab.txt"
DEFAULT_V43_CKPT = Path("/home/antigravity/flash_v4_train/runs/flash_v4_3/checkpoint_best.pt")
DEFAULT_RUN_DIR = Path("/home/antigravity/flash_v4_train/runs/flash_v4_4")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--init-v43", type=Path, default=DEFAULT_V43_CKPT)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--train-manifests", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=450)
    parser.add_argument("--max-minutes", type=float, default=35.0)
    parser.add_argument("--lr", type=float, default=2.4e-4)
    parser.add_argument("--min-lr", type=float, default=2.0e-5)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.45)
    parser.add_argument("--neck-lr-mult", type=float, default=0.75)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--sgm-weight", type=float, default=0.12)
    parser.add_argument("--aug-strength", type=float, default=0.55)
    parser.add_argument("--warmup-steps", type=int, default=25)
    parser.add_argument("--val-every", type=int, default=90)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=144)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    vocab = Vocab(args.vocab)
    model = FlashRepSVTRv43(num_classes=len(vocab), use_sgm=True)

    start_step = 0
    best_score = 999.0
    ema = None

    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        start_step = int(ckpt.get("global_step", 0))
        best_score = float(ckpt.get("best_cer", 999.0))
        ema = ModelEMA(model, decay=0.996)
        if "ema_state_dict" in ckpt:
            ema.shadow = {k: v.detach().clone() for k, v in ckpt["ema_state_dict"].items()}
        print(f"[RESUME] {args.resume} step={start_step} best={best_score:.2f}%", flush=True)
    else:
        ckpt = torch.load(args.init_v43, map_location="cpu", weights_only=False)
        src_sd = ckpt.get("ema_state_dict", ckpt.get("model_state_dict", ckpt))
        missing, unexpected = model.load_state_dict(src_sd, strict=False)
        ema = ModelEMA(model, decay=0.996)
        print(
            f"[WARM-START v4.3] {args.init_v43} (missing={len(missing)}, unexpected={len(unexpected)})",
            flush=True,
        )

    eval_model = FlashRepSVTRv43(num_classes=len(vocab), use_sgm=False)

    train_specs = parse_manifest_specs(args.train_manifests)
    train_ds = FlashLineDatasetV44(
        train_specs, vocab, img_h=48, max_w=896, augment=True, aug_strength=args.aug_strength, seed=args.seed
    )
    val_sets = {
        "toan11": Path("/home/antigravity/flash_v4_train/dataset/toan11/val_toan11.jsonl"),
        "viethtr": Path("/home/antigravity/flash_v4_train/dataset/viethtr/val_viethtr.jsonl"),
        "vnondb": Path("/home/antigravity/flash_v4_train/dataset_v42/vnondb/val_vnondb.jsonl"),
        "uit": Path("/home/antigravity/flash_v4_train/dataset_v42/uit_hwdb/val_uit.jsonl"),
        "math": Path("/home/antigravity/flash_v4_train/dataset_v42/synth_v2/val_synth_v2.jsonl"),
    }
    val_loaders = {}
    for k, vp in val_sets.items():
        if vp.exists():
            vds = FlashLineDatasetV44([(vp, 1.0)], vocab, img_h=48, max_w=896, augment=False, seed=44)
            val_loaders[k] = DataLoader(vds, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_v43_batch)

    sampler = LengthBucketBatchSampler([s[3] for s in train_ds.samples], batch_size=args.batch_size, seed=args.seed + start_step)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0, collate_fn=collate_v43_batch)

    optimizer = build_optimizer_v43(model, args.lr, args.weight_decay, args.backbone_lr_mult, args.neck_lr_mult)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    ce_loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    def set_lr(step: int):
        if step < args.warmup_steps:
            ratio = (step + 1) / max(1, args.warmup_steps)
            cur = args.lr * ratio
        else:
            prog = min(1.0, (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps))
            cur = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        mults = {"encoder": args.backbone_lr_mult, "svtr_encoder": args.neck_lr_mult, "fc": 1.0, "sgm": 1.0}
        for g in optimizer.param_groups:
            g["lr"] = cur * mults.get(g.get("name", "fc"), 1.0)
        return cur

    def run_val(step: int):
        nonlocal best_score
        eval_model.load_state_dict({k: v for k, v in ema.shadow.items() if not k.startswith("sgm.")}, strict=True)
        res = {}
        for k, ldr in val_loaders.items():
            m, _ = evaluate_v43(eval_model, ldr, vocab, max_batches=12)
            res[k] = m
        comb = (
            0.25 * res["toan11"]["cer"]
            + 0.25 * res["viethtr"]["cer"]
            + 0.25 * res["vnondb"]["cer"]
            + 0.15 * res["uit"]["cer"]
            + 0.10 * res["math"]["cer"]
        )
        row = {
            "step": step,
            "combined_cer": round(comb, 2),
            "toan11": round(res["toan11"]["cer"], 2),
            "viethtr": round(res["viethtr"]["cer"], 2),
            "vnondb": round(res["vnondb"]["cer"], 2),
            "uit": round(res["uit"]["cer"], 2),
            "math": round(res["math"]["cer"], 2),
            "dia_t11": round(res["toan11"].get("dia_err", res["toan11"].get("diacritic_err", 0.0)), 2),
            "dia_hw": round(res["viethtr"].get("dia_err", res["viethtr"].get("diacritic_err", 0.0)), 2),
        }
        print(
            f"[VAL step={step}] comb={comb:.2f}% | t11={row['toan11']}% | htr={row['viethtr']}% | "
            f"vnondb={row['vnondb']}% | uit={row['uit']}% | math={row['math']}%",
            flush=True,
        )
        with (args.run_dir / "train_history.jsonl").open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(row, ensure_ascii=False) + "\n")
        state = {
            "global_step": step,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.shadow,
            "best_cer": min(best_score, comb),
            "metrics": row,
            "num_classes": len(vocab),
            "img_h": 48,
            "stride_w": 4,
            "arch": "FlashRepSVTRv44",
        }
        torch.save(state, args.run_dir / "checkpoint_last.pt")
        if comb < best_score:
            best_score = comb
            state["best_cer"] = best_score
            torch.save(state, args.run_dir / "checkpoint_best.pt")
            print(f"  -> NEW BEST checkpoint_best.pt (comb={best_score:.2f}%)", flush=True)

    # Baseline val at step 0 (only if fresh start, not resuming)
    if start_step == 0 and not (args.resume and args.resume.exists()):
        run_val(0)

    t_start = time.time()
    step = start_step
    running_loss = 0.0
    n_loss = 0
    epoch = 0
    optimizer.zero_grad(set_to_none=True)
    accum = 0

    while step < args.max_steps and (time.time() - t_start) / 60.0 < args.max_minutes:
        epoch += 1
        sampler.seed = args.seed + epoch * 17
        for batch in train_loader:
            if step >= args.max_steps or (time.time() - t_start) / 60.0 >= args.max_minutes:
                break
            model.train()
            in_lens = (batch["valid_widths"] // 4).clamp(min=1)
            if args.sgm_weight > 0 and model.sgm is not None:
                logits, l2r, r2l = model(batch["images"], return_sgm=True)
                in_lens = in_lens.clamp(max=logits.shape[0])
                ctc_loss = ctc_loss_fn(logits.log_softmax(dim=-1), batch["targets"], in_lens, batch["target_lengths"])
                sgm_loss = 0.5 * (
                    ctc_loss_fn(l2r.log_softmax(dim=-1), batch["targets"], in_lens, batch["target_lengths"])
                    + ctc_loss_fn(r2l.log_softmax(dim=-1), batch["targets"], in_lens, batch["target_lengths"])
                )
                loss = ctc_loss + args.sgm_weight * sgm_loss
            else:
                logits = model(batch["images"], return_sgm=False)
                in_lens = in_lens.clamp(max=logits.shape[0])
                loss = ctc_loss_fn(logits.log_softmax(dim=-1), batch["targets"], in_lens, batch["target_lengths"])

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                continue

            (loss / args.grad_accum).backward()
            running_loss += float(loss.item())
            n_loss += 1
            accum += 1

            if accum >= args.grad_accum:
                cur_lr = set_lr(step)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model, step + 1)
                accum = 0
                step += 1

                if step % args.log_every == 0:
                    elapsed = (time.time() - t_start) / 60.0
                    print(
                        f"[step {step}/{args.max_steps}] loss={running_loss/max(1,n_loss):.4f} "
                        f"lr={cur_lr:.2e} elapsed={elapsed:.1f}m",
                        flush=True,
                    )
                    running_loss = 0.0
                    n_loss = 0

                if step % args.val_every == 0:
                    run_val(step)

    if step > start_step and step % args.val_every != 0:
        run_val(step)
    print(f"[DONE] Flash v4.4 finished at step={step}, best_comb={best_score:.2f}%", flush=True)


if __name__ == "__main__":
    main()
