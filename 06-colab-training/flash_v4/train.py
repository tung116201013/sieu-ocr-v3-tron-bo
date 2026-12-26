#!/usr/bin/env python3
"""
Huấn luyện Flash v4.1 (FlashRepSVTR-CTC, H=48px) trên CPU theo chặng có checkpoint & --resume.
Hỗ trợ:
  - Warm-start từ OpenOCR openocr_repsvtr_ch.pth (differential LR & tùy chọn freeze encoder bước đầu)
  - EMA weights, AdamW + CosineLR có warmup
  - Ngân sách thời gian --max-minutes để không bao giờ bị timeout
  - Theo dõi val_cer, val_wer, val_diacritic_err và lưu checkpoint_last.pt / checkpoint_best.pt
"""

import argparse
import copy
import json
import math
import os
import random
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import FlashLineDataset, Vocab, collate_flash_batch
from model import FlashRepSVTR


REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
DEFAULT_VOCAB = REPO_ROOT / "05-models/flash_vocab.txt"
DEFAULT_PRETRAINED = Path("/home/antigravity/flash_v4_train/pretrained/openocr_repsvtr_ch.pth")
DEFAULT_DATA_ROOT = Path("/home/antigravity/flash_v4_train/dataset")
DEFAULT_RUN_DIR = Path("/home/antigravity/flash_v4_train/runs/flash_v4_1")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def levenshtein(seq1, seq2) -> int:
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        c1 = seq1[i - 1]
        for j in range(1, m + 1):
            cost = 0 if c1 == seq2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def fold_vi_char(ch: str) -> str:
    if ch == "đ":
        return "d"
    if ch == "Đ":
        return "D"
    nfd = unicodedata.normalize("NFD", ch)
    base = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return base.lower()


VI_DIACRITIC_BASES = set("aeiouyd")


def compute_metrics(preds: List[str], refs: List[str]) -> Dict[str, float]:
    tot_chars = 0
    tot_char_err = 0
    tot_words = 0
    tot_word_err = 0
    dia_total = 0
    dia_err = 0
    exact = 0

    for p, r in zip(preds, refs):
        p = unicodedata.normalize("NFC", p.strip())
        r = unicodedata.normalize("NFC", r.strip())
        if p == r:
            exact += 1
        tot_chars += max(1, len(r))
        tot_char_err += levenshtein(p, r)

        pw = p.split()
        rw = r.split()
        tot_words += max(1, len(rw))
        tot_word_err += levenshtein(pw, rw)

        # Diacritic error on aligned positions (approximation via min len / word alignment)
        for ch_p, ch_r in zip(p, r):
            br = fold_vi_char(ch_r)
            if br in VI_DIACRITIC_BASES:
                dia_total += 1
                if fold_vi_char(ch_p) == br and ch_p.lower() != ch_r.lower():
                    dia_err += 1

    return {
        "cer": round(100.0 * tot_char_err / max(1, tot_chars), 2),
        "wer": round(100.0 * tot_word_err / max(1, tot_words), 2),
        "dia_err": round(100.0 * dia_err / max(1, dia_total), 2),
        "exact": round(100.0 * exact / max(1, len(refs)), 2),
        "n": len(refs),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    vocab: Vocab,
    max_batches: int = 0,
) -> Tuple[Dict[str, float], List[Tuple[str, str]]]:
    model.eval()
    preds: List[str] = []
    refs: List[str] = []
    for b_idx, batch in enumerate(loader):
        if max_batches > 0 and b_idx >= max_batches:
            break
        images = batch["images"]
        logits = model(images)  # [T, B, C]
        arg = logits.argmax(dim=-1)  # [T, B]
        B = arg.shape[1]
        for i in range(B):
            # Only decode up to valid width // 8
            t_valid = max(1, int(batch["valid_widths"][i].item()) // 8)
            seq = arg[:t_valid, i].tolist()
            preds.append(vocab.decode_ctc_greedy(seq))
        refs.extend(batch["texts"])

    metrics = compute_metrics(preds, refs)
    samples = list(zip(refs[:5], preds[:5]))
    return metrics, samples


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module, step: int = 1):
        d = min(self.decay, float(1 + step) / float(10 + step))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def load_into(self, model: nn.Module):
        model.load_state_dict(self.shadow, strict=True)


def parse_manifest_specs(specs: List[str]) -> List[Tuple[Path, float]]:
    out = []
    for s in specs:
        if ":" in s:
            p, w = s.rsplit(":", 1)
            out.append((Path(p), float(w)))
        else:
            out.append((Path(s), 1.0))
    return out


def build_optimizer(model: FlashRepSVTR, lr: float, weight_decay: float, backbone_lr_mult: float, neck_lr_mult: float):
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    neck_params = [p for p in model.svtr_encoder.parameters() if p.requires_grad]
    head_params = [p for p in model.fc.parameters() if p.requires_grad]

    groups = []
    if enc_params:
        groups.append({"params": enc_params, "lr": lr * backbone_lr_mult, "name": "encoder"})
    if neck_params:
        groups.append({"params": neck_params, "lr": lr * neck_lr_mult, "name": "svtr_encoder"})
    if head_params:
        groups.append({"params": head_params, "lr": lr, "name": "fc"})
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)


def set_backbone_trainable(model: FlashRepSVTR, trainable: bool):
    for p in model.encoder.parameters():
        p.requires_grad = trainable
    if not trainable:
        model.encoder.eval()


def main():
    parser = argparse.ArgumentParser(description="Train Flash v4.1 (RepSVTR-CTC) on CPU with checkpoints")
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--resume", type=Path, default=None)

    parser.add_argument(
        "--train-manifests",
        nargs="+",
        default=[
            f"{DEFAULT_DATA_ROOT}/toan11/train_toan11.jsonl:3.0",
            f"{DEFAULT_DATA_ROOT}/viethtr/train_viethtr.jsonl:0.5",
            f"{DEFAULT_DATA_ROOT}/synth/train_synth.jsonl:1.0",
        ],
    )
    parser.add_argument(
        "--val-toan11",
        type=Path,
        default=DEFAULT_DATA_ROOT / "toan11/val_toan11.jsonl",
    )
    parser.add_argument(
        "--val-viethtr",
        type=Path,
        default=DEFAULT_DATA_ROOT / "viethtr/val_viethtr.jsonl",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-steps-per-run", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--max-minutes", type=float, default=7.0, help="Time budget per invocation")
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.15)
    parser.add_argument("--neck-lr-mult", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--total-steps", type=int, default=4000)
    parser.add_argument("--freeze-encoder-steps", type=int, default=120, help="Freeze RepSVTR encoder for initial steps")
    parser.add_argument("--aug-strength", type=float, default=0.8)
    parser.add_argument("--max-w", type=int, default=448)
    parser.add_argument("--val-max-batches", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    vocab = Vocab(args.vocab)
    print(f"[Init] vocab={len(vocab)}, threads={args.threads}, run_dir={args.run_dir}", flush=True)

    train_specs = parse_manifest_specs(args.train_manifests)
    train_ds = FlashLineDataset(
        train_specs,
        vocab=vocab,
        img_h=48,
        max_w=args.max_w,
        augment=True,
        aug_strength=args.aug_strength,
        seed=args.seed,
    )
    val_toan11_ds = FlashLineDataset(
        [(args.val_toan11, 1.0)],
        vocab=vocab,
        img_h=48,
        max_w=512,
        augment=False,
    )
    val_viethtr_ds = FlashLineDataset(
        [(args.val_viethtr, 0.25)],  # ~250 lines for fast CPU val
        vocab=vocab,
        img_h=48,
        max_w=512,
        augment=False,
    )

    print(
        f"[Data] train={len(train_ds)} lines | val_toan11={len(val_toan11_ds)} | val_viethtr={len(val_viethtr_ds)}",
        flush=True,
    )
    if len(train_ds) == 0:
        raise RuntimeError("Empty training dataset! Check manifests.")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_flash_batch,
        drop_last=True,
    )
    val_toan11_loader = DataLoader(
        val_toan11_ds,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_flash_batch,
    )
    val_viethtr_loader = (
        DataLoader(val_viethtr_ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_flash_batch)
        if len(val_viethtr_ds) > 0
        else None
    )

    model = FlashRepSVTR(num_classes=len(vocab), drop_rate=0.1, attn_drop_rate=0.1)
    start_epoch = 0
    global_step = 0
    best_cer = 999.0

    if args.resume and args.resume.exists():
        ckpt = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        start_epoch = ckpt.get("epoch", 0)
        global_step = ckpt.get("global_step", 0)
        best_cer = ckpt.get("best_cer", 999.0)
        print(f"[Resume] Loaded {args.resume} (epoch={start_epoch}, step={global_step}, best_cer={best_cer:.2f}%)", flush=True)
    else:
        if args.pretrained and args.pretrained.exists():
            model.load_openocr_pretrained(args.pretrained, verbose=True)
        else:
            print("[Warn] Training from scratch (no pretrained weights found).", flush=True)

    # Initial freeze state
    encoder_frozen = global_step < args.freeze_encoder_steps
    set_backbone_trainable(model, not encoder_frozen)
    optimizer = build_optimizer(model, args.lr, args.weight_decay, args.backbone_lr_mult, args.neck_lr_mult)
    ema = ModelEMA(model, decay=0.995)

    if args.resume and args.resume.exists():
        ckpt = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        if "ema_state_dict" in ckpt:
            ema.shadow = ckpt["ema_state_dict"]
        if "optimizer_state_dict" in ckpt and not encoder_frozen:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception as e:
                print(f"[Resume] Optimizer state skipped (param groups changed): {e}", flush=True)

    ctc_loss_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    def get_lr_scale(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        progress = min(1.0, float(step - args.warmup_steps) / float(max(1, args.total_steps - args.warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    def update_lr(step: int):
        scale = get_lr_scale(step)
        for g in optimizer.param_groups:
            name = g.get("name", "fc")
            mult = 1.0
            if name == "encoder":
                mult = args.backbone_lr_mult
            elif name == "svtr_encoder":
                mult = args.neck_lr_mult
            g["lr"] = args.lr * mult * scale

    def save_ckpt(path: Path, epoch_idx: int, step_idx: int, cur_best: float, metrics: Dict):
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.shadow,
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch_idx,
                "global_step": step_idx,
                "best_cer": cur_best,
                "metrics": metrics,
                "num_classes": len(vocab),
                "img_h": 48,
            },
            str(path),
        )

    t_start = time.time()
    max_seconds = args.max_minutes * 60.0
    steps_this_run = 0
    stop_early = False

    for epoch in range(start_epoch, args.epochs):
        model.train()
        if encoder_frozen:
            model.encoder.eval()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        loss_count = 0
        t_log = time.time()

        for b_idx, batch in enumerate(train_loader):
            # Check unfreeze transition
            if encoder_frozen and global_step >= args.freeze_encoder_steps:
                encoder_frozen = False
                set_backbone_trainable(model, True)
                model.train()
                optimizer = build_optimizer(model, args.lr, args.weight_decay, args.backbone_lr_mult, args.neck_lr_mult)
                print(f"[Step {global_step}] Unfroze RepSVTR encoder (differential LR active).", flush=True)

            images = batch["images"]
            targets = batch["targets"]
            target_lengths = batch["target_lengths"]
            input_lengths = torch.clamp(batch["valid_widths"] // 8, min=1)

            logits = model(images)  # [T, B, C]
            T = logits.shape[0]
            input_lengths = torch.clamp(input_lengths, max=T)

            log_probs = logits.log_softmax(dim=-1)
            loss = ctc_loss_fn(log_probs, targets, input_lengths, target_lengths)

            if not torch.isfinite(loss):
                print(f"[Warn] Non-finite loss at step {global_step}, skipping batch.", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue

            (loss / args.grad_accum).backward()
            running_loss += float(loss.item())
            loss_count += 1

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
                    avg_l = running_loss / max(1, loss_count)
                    cur_lr = optimizer.param_groups[-1]["lr"]
                    print(
                        f"Ep {epoch+1}/{args.epochs} | step={global_step} | loss={avg_l:.4f} | "
                        f"lr={cur_lr:.2e} | {dt/args.log_every:.2f}s/step | "
                        f"elapsed={(time.time()-t_start)/60:.1f}m",
                        flush=True,
                    )
                    running_loss = 0.0
                    loss_count = 0
                    t_log = time.time()

                if args.save_every > 0 and global_step % args.save_every == 0:
                    save_ckpt(args.run_dir / "checkpoint_last.pt", epoch, global_step, best_cer, {})

                if args.max_steps_per_run > 0 and steps_this_run >= args.max_steps_per_run:
                    stop_early = True
                    break
                if (time.time() - t_start) >= max_seconds:
                    stop_early = True
                    break

        # Evaluate at end of epoch or time budget
        eval_model = copy.deepcopy(model)
        ema.load_into(eval_model)
        m_toan11, samples_t11 = evaluate(eval_model, val_toan11_loader, vocab, max_batches=args.val_max_batches)
        m_viethtr = {}
        if val_viethtr_loader is not None:
            m_viethtr, _ = evaluate(eval_model, val_viethtr_loader, vocab, max_batches=min(15, args.val_max_batches))

        combined_cer = m_toan11["cer"]
        if m_viethtr:
            combined_cer = round(0.65 * m_toan11["cer"] + 0.35 * m_viethtr["cer"], 2)

        record = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "val_toan11": m_toan11,
            "val_viethtr": m_viethtr,
            "combined_cer": combined_cer,
            "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        }
        print("[VAL]", json.dumps(record, ensure_ascii=False), flush=True)
        for ref, pred in samples_t11[:3]:
            print(f"  REF : {ref}", flush=True)
            print(f"  PRED: {pred}", flush=True)

        with (args.run_dir / "train_history.jsonl").open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(record, ensure_ascii=False) + "\n")

        next_epoch = epoch if stop_early else epoch + 1
        if combined_cer < best_cer:
            best_cer = combined_cer
            save_ckpt(args.run_dir / "checkpoint_best.pt", next_epoch, global_step, best_cer, record)
            print(f"[BEST] Saved checkpoint_best.pt (combined_cer={best_cer:.2f}%)", flush=True)

        save_ckpt(args.run_dir / "checkpoint_last.pt", next_epoch, global_step, best_cer, record)

        if stop_early:
            print(f"[Stop] Reached run budget (steps_this_run={steps_this_run}, elapsed={(time.time()-t_start)/60:.1f}m).", flush=True)
            break


if __name__ == "__main__":
    main()
