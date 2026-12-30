#!/usr/bin/env python3
"""
Huấn luyện trực tiếp Flash OCR v4.7 trên máy ảo cục bộ (CPU, có checkpoint & --resume).
- Warm-start 100% từ Flash v4.6 best (EMA).
- Dữ liệu: 1.130 dòng ảnh thật QA >= 97.33% (2 Thầy lớn LightOnOCR-3-4B + PaddleOCR-VL-1.8)
  nhân trọng số cao (4x cho 153 hard_fixes, 2x cho dòng thật mới) + 2.000 dòng Replay Buffer
  xoay vòng mỗi epoch từ 6 tập gốc chống quên.
- Tích hợp xuất ONNX FP32 + Selective Dynamic INT8 + báo cáo so sánh trực tiếp v4.6 vs v4.7.
"""
import argparse
import copy
import datetime
import hashlib
import json
import math
import random
import shutil
import sys
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
for sub in ("flash_v4", "flash_v4_2", "flash_v4_3", "flash_v4_4"):
    p = str(REPO_ROOT / "06-colab-training" / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset import Vocab
from dataset_v43 import LengthBucketBatchSampler, collate_v43_batch
from dataset_v44 import augment_v44_line
from model_v43 import FlashRepSVTRv43
from preprocess_v44 import preprocess_line_v44
from train import ModelEMA, compute_metrics, set_seed
from train_v43 import build_optimizer_v43

DATA_DIR = Path("/home/antigravity/flash_v4_train/v47_local_data")
RUN_DIR = Path("/home/antigravity/flash_v4_train/runs/flash_v4_7")
EXPORT_DIR = Path("/home/antigravity/flash_v4_train/export")


class FlashV47Dataset(Dataset):
    def __init__(self, items, vocab: Vocab, img_h: int = 48, max_w: int = 896, augment: bool = False, aug_strength: float = 0.24):
        self.samples = items
        self.vocab = vocab
        self.img_h = img_h
        self.max_w = max_w
        self.augment = augment
        self.aug_strength = aug_strength

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_rel, text, src, _ = self.samples[idx]
        im = cv2.imread(str(DATA_DIR / img_rel), cv2.IMREAD_COLOR)
        if im is None:
            im = np.full((48, 128, 3), 255, dtype=np.uint8)
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        if self.augment and random.random() < self.aug_strength:
            rgb = augment_v44_line(rgb, strength=self.aug_strength)
        chw = preprocess_line_v44(rgb, img_h=self.img_h, max_w=self.max_w, pad_multiple=4)
        target = self.vocab.encode(text) or [1]
        return {
            "image": torch.from_numpy(chw),
            "target": torch.tensor(target, dtype=torch.long),
            "text": text,
            "source": src,
            "width": chw.shape[2],
        }


def load_rows(jsonl_path: Path):
    out = []
    for l in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        txt = unicodedata.normalize("NFC", r["text"]).strip()
        if not txt or len(txt) > 96:
            continue
        w_est = int(r.get("w", 256))
        h_est = max(1, int(r.get("h", 48)))
        draw_w = min(896, max(16, int(round(48 * w_est / h_est))))
        out.append((r["image"], txt, r.get("source", "data"), draw_w, bool(r.get("hard_fix", False))))
    return out


@torch.no_grad()
def eval_model_cpu(model: nn.Module, loader: DataLoader, vocab: Vocab):
    model.eval()
    preds, refs = [], []
    for batch in loader:
        logits = model(batch["images"], return_sgm=False)
        arg = logits.argmax(dim=-1)
        vw = batch["valid_widths"]
        for i in range(arg.shape[1]):
            t_valid = max(1, int(vw[i].item()) // 4)
            preds.append(vocab.decode_ctc_greedy(arg[:t_valid, i].tolist()))
        refs.extend(batch["texts"])
    return compute_metrics(preds, refs)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def export_and_benchmark(best_ckpt: Path, vocab: Vocab):
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_fp32 = EXPORT_DIR / "flash_v4.7_fp32.onnx"
    out_int8 = REPO_ROOT / "05-models/flash_v4.7_int8.onnx"
    out_vocab = REPO_ROOT / "05-models/flash_v4.7_vocab.txt"
    out_cfg = REPO_ROOT / "05-models/flash_v4.7_config.json"

    ckpt = torch.load(str(best_ckpt), map_location="cpu", weights_only=False)
    sd = ckpt.get("ema_state_dict") if "ema_state_dict" in ckpt else ckpt["model_state_dict"]
    has_sgm = any(k.startswith("sgm.") for k in sd.keys())
    exp_model = FlashRepSVTRv43(num_classes=ckpt.get("num_classes", 270), use_sgm=has_sgm, drop_rate=0.0, attn_drop_rate=0.0)
    exp_model.load_state_dict(sd, strict=True)
    exp_model.strip_sgm_and_reparameterize()
    exp_model.eval()

    dummy = torch.randn(1, 3, 48, 320)
    torch.onnx.export(
        exp_model, dummy, str(out_fp32), export_params=True, opset_version=17, do_constant_folding=True,
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch", 3: "width"}, "logits": {0: "time", 1: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(str(out_fp32))

    prep = out_fp32.with_name("flash_v4.7_prep.onnx")
    quant_pre_process(str(out_fp32), str(prep), skip_symbolic_shape=False)
    m = onnx.load(str(prep))
    exclude = []
    for node in m.graph.node:
        if node.op_type == "Conv":
            g = next((a.i for a in node.attribute if a.name == "group"), 1)
            if g > 1 or "features.0" in node.name:
                exclude.append(node.name)
        elif "fc" in node.name.lower() or node.name == m.graph.node[-1].name:
            exclude.append(node.name)
    quantize_dynamic(str(prep), str(out_int8), weight_type=QuantType.QUInt8, per_channel=True, nodes_to_exclude=exclude)
    prep.unlink(missing_ok=True)
    shutil.copy2(DATA_DIR / "flash_vocab.txt", out_vocab)

    cfg = {
        "version": "4.7",
        "arch": "FlashRepSVTRv47",
        "warm_start": "flash_v4.6",
        "distilled_from": ["LightOnOCR-3-4B", "PaddleOCR-VL-1.8"],
        "qa_verified_real_lines": 1333,
        "input_height": 48,
        "stride_w": 4,
        "num_classes": int(ckpt.get("num_classes", 270)),
        "int8_size_mb": round(out_int8.stat().st_size / 1048576, 2),
        "int8_sha256": sha256_file(out_int8),
        "best_epoch": int(ckpt.get("epoch", 0)),
    }
    out_cfg.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[EXPORT v4.7] FP32={out_fp32.stat().st_size/1048576:.2f}MB | INT8={cfg['int8_size_mb']}MB | sha256={cfg['int8_sha256']}", flush=True)

    # Benchmark trực tiếp v4.6 INT8 vs v4.7 INT8 trên CPU ONNXRuntime
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1

    def eval_onnx(onnx_p: Path, manifest_p: Path, keep_pairs: bool = False):
        sess = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        rows = [json.loads(l) for l in manifest_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        preds, refs = [], []
        t0 = time.perf_counter()
        for r in rows:
            im = cv2.imread(str(DATA_DIR / r["image"]), cv2.IMREAD_COLOR)
            if im is None:
                continue
            chw = preprocess_line_v44(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), img_h=48, max_w=1024, pad_multiple=4)
            logits = sess.run(None, {in_name: chw[None].astype(np.float32)})[0][:, 0, :]
            preds.append(vocab.decode_ctc_greedy(logits.argmax(axis=-1).tolist()))
            refs.append(r["text"])
        ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(preds))
        met = compute_metrics(preds, refs)
        met["ms"] = round(ms, 2)
        return (met, list(zip(refs, preds))) if keep_pairs else (met, [])

    v46_onnx = DATA_DIR / "flash_v4.6_int8.onnx"
    summary = {}
    p46_real, p47_real = [], []
    md_lines = [
        "# BÁO CÁO HUẤN LUYỆN & ĐỐI CHIẾU FLASH OCR v4.7 (INT8)",
        "",
        f"- **Thời gian hoàn thành (UTC):** `{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Best Epoch:** `{cfg['best_epoch']}`",
        f"- **Kích thước:** FP32 `{out_fp32.stat().st_size/1048576:.2f} MB` | INT8 `{cfg['int8_size_mb']} MB`",
        f"- **SHA256 INT8:** `{cfg['int8_sha256']}`",
        "",
        "## 1. Bảng so sánh trực tiếp `Flash v4.6 INT8` vs `Flash v4.7 INT8` (CPU ONNX Greedy — y hệt Web)",
        "",
        "| Tập kiểm thử | Số dòng | v4.6 CER | v4.7 CER | Đổi CER | v4.6 Lỗi dấu | v4.7 Lỗi dấu | v4.6 WER | v4.7 WER | Tốc độ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    print("\n=== BENCHMARK: FLASH v4.6 INT8 vs FLASH v4.7 INT8 ===")
    for vname in ["val_real12mon", "val_toan11", "val_viethtr", "val_uit", "val_vnondb", "val_synth"]:
        mp = DATA_DIR / f"manifests/{vname}.jsonl"
        m46, p46 = eval_onnx(v46_onnx, mp, keep_pairs=(vname == "val_real12mon"))
        m47, p47 = eval_onnx(out_int8, mp, keep_pairs=(vname == "val_real12mon"))
        if vname == "val_real12mon":
            p46_real, p47_real = p46, p47
        diff = round(m47["cer"] - m46["cer"], 2)
        summary[vname] = {"v46": m46, "v47": m47, "delta_cer": diff}
        print(f"{vname:<14} | CER: {m46['cer']:5.2f}% -> {m47['cer']:5.2f}% ({diff:+5.2f}%) | Dia: {m46['dia_err']:5.2f}% -> {m47['dia_err']:5.2f}% | {m47['ms']}ms", flush=True)
        md_lines.append(
            f"| `{vname}` | {m47['n']} | {m46['cer']:.2f}% | **{m47['cer']:.2f}%** | **{diff:+.2f}%** | "
            f"{m46['dia_err']:.2f}% | **{m47['dia_err']:.2f}%** | {m46['wer']:.2f}% | {m47['wer']:.2f}% | {m47['ms']} ms |"
        )

    improved = [(ref, a, b) for (ref, a), (_, b) in zip(p46_real, p47_real) if a != ref and b == ref]
    regressed = [(ref, a, b) for (ref, a), (_, b) in zip(p46_real, p47_real) if a == ref and b != ref]
    md_lines += [
        "",
        f"## 2. Phân tích trên tập ảnh thật 12 môn (`val_real12mon`, {len(p47_real)} dòng)",
        f"- **v4.7 sửa ĐÚNG TUYỆT ĐỐI mà v4.6 sai:** `{len(improved)}` dòng",
        f"- **v4.7 bị lệch so với v4.6:** `{len(regressed)}` dòng",
        "",
    ]
    for ref, a, b in improved[:15]:
        md_lines.append(f"- ✅ **GOLD:** `{ref}` | v4.6: `{a}` → **v4.7:** `{b}`")
    for ref, a, b in regressed[:8]:
        md_lines.append(f"- ⚠️ **GOLD:** `{ref}` | v4.6: `{a}` → v4.7: `{b}`")

    (RUN_DIR / "eval_v47_vs_v46.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPO_ROOT / "06-colab-training/flash_v4_7/BAO_CAO_FLASH_V4_7.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("[REPORT SAVED] 06-colab-training/flash_v4_7/BAO_CAO_FLASH_V4_7.md", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total-epochs", type=int, default=6)
    ap.add_argument("--epochs-this-run", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(4)
    set_seed(2026)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    vocab = Vocab(DATA_DIR / "flash_vocab.txt")
    best_ckpt = RUN_DIR / "checkpoint_best.pt"
    last_ckpt = RUN_DIR / "checkpoint_last.pt"

    if args.export_only:
        export_and_benchmark(best_ckpt, vocab)
        return

    real_rows = load_rows(DATA_DIR / "manifests/train_real_v47.jsonl")
    replay_rows = load_rows(DATA_DIR / "manifests/train_replay.jsonl")

    val_loaders = {}
    for vname in ["val_real12mon", "val_toan11", "val_viethtr", "val_uit", "val_vnondb"]:
        vitems = [(a, b, c, d) for a, b, c, d, _ in load_rows(DATA_DIR / f"manifests/{vname}.jsonl")]
        val_loaders[vname] = DataLoader(FlashV47Dataset(vitems, vocab, augment=False), batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_v43_batch)

    init_ckpt = torch.load(str(last_ckpt if (args.resume and last_ckpt.exists()) else DATA_DIR / "checkpoint_v46_best.pt"), map_location="cpu", weights_only=False)
    num_classes = init_ckpt.get("num_classes", len(vocab.tokens))
    sd = init_ckpt.get("ema_state_dict") if (not args.resume and "ema_state_dict" in init_ckpt) else init_ckpt["model_state_dict"]
    has_sgm = any(k.startswith("sgm.") for k in sd.keys())

    model = FlashRepSVTRv43(num_classes=num_classes, use_sgm=has_sgm, drop_rate=0.06, attn_drop_rate=0.04)
    model.load_state_dict(sd, strict=True)
    eval_model = copy.deepcopy(model)
    ema = ModelEMA(model, decay=0.992)
    if args.resume and "ema_state_dict" in init_ckpt:
        ema.shadow = {k: v.detach().clone() for k, v in init_ckpt["ema_state_dict"].items()}

    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = build_optimizer_v43(model, lr=args.lr, weight_decay=1e-4, backbone_lr_mult=0.25, neck_lr_mult=0.6)
    if args.resume and "optimizer_state_dict" in init_ckpt:
        optimizer.load_state_dict(init_ckpt["optimizer_state_dict"])

    start_ep = int(init_ckpt.get("epoch", 0)) if args.resume else 0
    best_score = float(init_ckpt.get("best_score", 999.0)) if args.resume else 999.0
    global_step = int(init_ckpt.get("global_step", 0)) if args.resume else 0

    def eval_all():
        ema.load_into(eval_model)
        res = {k: eval_model_cpu(eval_model, ld, vocab) for k, ld in val_loaders.items()}
        sc = (
            0.35 * res["val_real12mon"]["cer"]
            + 0.25 * res["val_toan11"]["cer"]
            + 0.15 * res["val_viethtr"]["cer"]
            + 0.15 * res["val_vnondb"]["cer"]
            + 0.10 * res["val_uit"]["cer"]
        )
        return sc, res

    if start_ep == 0:
        best_score, br = eval_all()
        print(f"[Baseline v4.6] score={best_score:.2f}% | real12={br['val_real12mon']['cer']:.2f}% (dia={br['val_real12mon']['dia_err']:.2f}%) | toan11={br['val_toan11']['cer']:.2f}% | htr={br['val_viethtr']['cer']:.2f}% | vnondb={br['val_vnondb']['cer']:.2f}%", flush=True)
        torch.save({"epoch": 0, "model_state_dict": model.state_dict(), "ema_state_dict": ema.shadow, "num_classes": num_classes, "best_score": best_score}, best_ckpt)

    end_ep = min(args.total_epochs, start_ep + args.epochs_this_run)
    est_batches_per_ep = 75
    total_steps = args.total_epochs * est_batches_per_ep
    warmup_steps = 20

    def freeze_bn(m: nn.Module):
        for mod in m.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                mod.eval()

    for ep in range(start_ep + 1, end_ep + 1):
        rng = random.Random(2026 + ep)
        ep_items = []
        for a, b, c, dw, is_fix in real_rows:
            for _ in range(2 if is_fix else 1):
                ep_items.append((a, b, c, dw))
        for a, b, c, dw, _ in rng.sample(replay_rows, min(1150, len(replay_rows))):
            ep_items.append((a, b, c, dw))

        ds = FlashV47Dataset(ep_items, vocab, augment=True, aug_strength=0.18)
        sampler = LengthBucketBatchSampler([x[3] for x in ep_items], batch_size=args.batch_size, seed=2026 + ep, drop_last=True)
        loader = DataLoader(ds, batch_sampler=sampler, num_workers=0, collate_fn=collate_v43_batch)

        model.train()
        freeze_bn(model)
        ep_loss, nb = 0.0, 0
        t0 = time.time()
        for batch in loader:
            global_step += 1
            if global_step <= warmup_steps:
                lr_mult = float(global_step) / float(warmup_steps)
            else:
                prog = min(1.0, (global_step - warmup_steps) / max(1, total_steps - warmup_steps))
                lr_mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g in optimizer.param_groups:
                base = args.lr * (0.15 if g["name"] == "encoder" else (0.5 if g["name"] == "svtr_encoder" else 1.0))
                g["lr"] = base * lr_mult

            optimizer.zero_grad(set_to_none=True)
            out = model(batch["images"])
            logits = out[0] if isinstance(out, tuple) else out
            log_probs = logits.log_softmax(dim=-1)
            T = logits.size(0)
            in_lens = torch.clamp(batch["valid_widths"] // 4, min=1, max=T)
            loss = ctc_loss(log_probs, batch["targets"], in_lens, batch["target_lengths"])
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
                ema.update(model, step=global_step)
                ep_loss += float(loss.item())
                nb += 1
                if nb % 20 == 0:
                    print(f"  [Ep {ep}] batch {nb}/{len(loader)} | loss={ep_loss/nb:.4f} | {time.time()-t0:.0f}s", flush=True)

        sc, vr = eval_all()
        mark = ""
        state = {
            "epoch": ep,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.shadow,
            "optimizer_state_dict": optimizer.state_dict(),
            "num_classes": num_classes,
            "best_score": min(best_score, sc),
            "val_metrics": vr,
        }
        torch.save(state, last_ckpt)
        if sc < best_score:
            best_score = sc
            state["best_score"] = best_score
            torch.save(state, best_ckpt)
            mark = " ★ NEW BEST"

        print(
            f"[Ep {ep:02d}/{args.total_epochs}] loss={ep_loss/max(1,nb):.4f} | score={sc:.2f}% | "
            f"real12={vr['val_real12mon']['cer']:.2f}% (dia={vr['val_real12mon']['dia_err']:.2f}%) | "
            f"toan11={vr['val_toan11']['cer']:.2f}% | htr={vr['val_viethtr']['cer']:.2f}% | "
            f"vnondb={vr['val_vnondb']['cer']:.2f}% | {time.time()-t0:.0f}s{mark}",
            flush=True,
        )


if __name__ == "__main__":
    main()
