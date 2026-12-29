#!/usr/bin/env python3
"""
FlashClean-Tiny (NAFNet-style Residual U-Net siêu nhẹ, ~220K params -> ~300-450 KB INT8 ONNX):
Biến ảnh dòng chữ bị suy thoái (vở ô ly, lề đỏ, bóng râm điện thoại, mờ, nhiễu JPEG, watermark,
mực bút bi nhạt) -> ảnh nền trắng sạch, nét chữ & dấu thanh tiếng Việt sắc nét cho Flash OCR.
- Tối ưu chạy siêu nhanh (< 8 ms/dòng trên CPU/WASM) ở độ phân giải H=48 (hoặc H,W chia hết cho 4).
- Có 20% mẫu sạch -> sạch (identity) để đảm bảo không bao giờ làm hại ảnh PDF đã đẹp sẵn.
"""

import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
OUT_DIR = Path("/home/antigravity/flash_v4_train/runs/flash_clean_tiny")


class SimpleGate(nn.Module):
    """NAFNet SimpleGate: chia kênh làm 2 rồi nhân element-wise (nhanh, ONNX-friendly, không cần GELU/SiLU)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlockTiny(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(4, c)
        self.pw1 = nn.Conv2d(c, c * 2, 1)
        self.dw = nn.Conv2d(c * 2, c * 2, 3, padding=1, groups=c * 2)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.pw2 = nn.Conv2d(c, c, 1)
        self.norm2 = nn.GroupNorm(4, c)
        self.ffn1 = nn.Conv2d(c, c * 2, 1)
        self.ffn2 = nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw1(self.norm1(x))
        y = self.sg(self.dw(y))
        y = y * self.sca(y)
        y = x + self.pw2(y) * self.beta
        z = self.ffn2(self.sg(self.ffn1(self.norm2(y))))
        return y + z * self.gamma


class FlashCleanTiny(nn.Module):
    """Residual U-Net 3 mức dựa trên NAFBlockTiny (~210K params, input/output [B,3,H,W] in [0,1])."""
    def __init__(self, c: int = 24):
        super().__init__()
        self.intro = nn.Conv2d(3, c, 3, padding=1)
        self.enc1 = NAFBlockTiny(c)
        self.down1 = nn.Conv2d(c, c * 2, 2, stride=2)
        self.enc2 = NAFBlockTiny(c * 2)
        self.down2 = nn.Conv2d(c * 2, c * 4, 2, stride=2)
        self.mid = nn.Sequential(NAFBlockTiny(c * 4), NAFBlockTiny(c * 4))
        self.up2 = nn.Conv2d(c * 4, c * 2, 1)
        self.dec2 = NAFBlockTiny(c * 2)
        self.up1 = nn.Conv2d(c * 2, c, 1)
        self.dec1 = NAFBlockTiny(c)
        self.outro = nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f0 = self.intro(x)
        e1 = self.enc1(f0)
        e2 = self.enc2(self.down1(e1))
        m = self.mid(self.down2(e2))
        d2 = self.dec2(F.interpolate(self.up2(m), size=e2.shape[2:], mode="bilinear", align_corners=False) + e2)
        d1 = self.dec1(F.interpolate(self.up1(d2), size=e1.shape[2:], mode="bilinear", align_corners=False) + e1)
        return torch.clamp(x + self.outro(d1), 0.0, 1.0)


def degrade_line(clean_rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Tạo suy thoái thực tế mạnh: vở ô ly, lề đỏ, bóng râm điện thoại, mực nhạt, mờ, watermark, nén JPEG."""
    if rng.random() < 0.18:
        return clean_rgb.copy()  # 18% identity để bảo toàn ảnh sạch

    h, w = clean_rgb.shape[:2]
    x = clean_rgb.astype(np.float32)

    # 1. Làm nhạt mực bút bi / phai màu
    if rng.random() < 0.65:
        fade = rng.uniform(0.45, 0.85)
        x = 255.0 - (255.0 - x) * fade

    # 2. Lưới ô ly / kẻ ngang + đường lề đỏ (55% mẫu)
    if rng.random() < 0.55:
        step = rng.randint(10, 22)
        g_col = np.array([rng.uniform(165, 210), rng.uniform(175, 215), rng.uniform(180, 220)], np.float32)
        grid = np.full((h, w, 3), 255.0, dtype=np.float32)
        y0, x0 = rng.randint(0, step - 1), rng.randint(0, step - 1)
        for yy in range(y0, h, step):
            grid[yy, :] = g_col
        if rng.random() < 0.78:
            for xx in range(x0, w, step):
                grid[:, xx] = g_col
        if rng.random() < 0.25:  # đường kẻ lề đỏ dọc
            rx = rng.randint(8, max(9, min(w - 8, 90)))
            grid[:, rx] = np.array([220.0, 140.0, 145.0], np.float32)
        if rng.random() < 0.6:
            ang = rng.uniform(-2.0, 2.0)
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
            grid = cv2.warpAffine(grid, M, (w, h), borderValue=(255, 255, 255))
        x = x * (grid / 255.0)

    # 3. Watermark chữ xám chìm (20%)
    if rng.random() < 0.20:
        wm = np.full((h, w, 3), 255.0, dtype=np.float32)
        val = rng.randint(195, 225)
        cv2.putText(wm, "KET NOI TRI THUC", (rng.randint(0, max(1, w // 3)), rng.randint(24, h - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.7, 1.2), (val, val, val), 2, cv2.LINE_AA)
        x = np.minimum(x, wm)

    # 4. Bóng râm / ánh sáng không đều + ngả màu giấy chụp điện thoại (75%)
    if rng.random() < 0.75:
        gx = np.linspace(rng.uniform(0.62, 0.96), rng.uniform(0.62, 0.96), w, dtype=np.float32)[None, :]
        gy = np.linspace(rng.uniform(0.78, 1.0), rng.uniform(0.78, 1.0), h, dtype=np.float32)[:, None]
        illum = np.clip(gx * gy, 0.45, 1.0)
        tint = np.array([rng.uniform(0.92, 1.02), rng.uniform(0.94, 1.02), rng.uniform(0.88, 1.04)], np.float32)
        x = x * illum[:, :, None] * tint[None, None, :]

    # 5. Mờ nhẹ + nhiễu cảm biến + nén JPEG
    u8 = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.40:
        u8 = cv2.GaussianBlur(u8, (3, 3), rng.uniform(0.4, 0.9))
    if rng.random() < 0.45:
        noise = np.random.normal(0, rng.uniform(2.0, 7.0), u8.shape).astype(np.float32)
        u8 = np.clip(u8.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(45, 82)])
        if ok:
            u8 = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return u8


def make_clean_target(rgb: np.ndarray) -> np.ndarray:
    """Chuẩn hóa ảnh gốc về nền trắng tinh (255), nét chữ đậm rõ làm target cho FlashClean-Tiny."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    p85 = float(np.percentile(gray, 85))
    if p85 < 245:
        rgb = np.clip(rgb.astype(np.float32) * (255.0 / max(140.0, p85)), 0, 255).astype(np.uint8)
    gray2 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    out = np.where(gray2[:, :, None] >= 228, 255, rgb).astype(np.uint8)
    return out


class CleanLineDataset(Dataset):
    def __init__(self, paths: List[str], crop_w: int = 256, seed: int = 46):
        self.paths = paths
        self.crop_w = crop_w
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        bgr = cv2.imread(self.paths[idx], cv2.IMREAD_COLOR)
        if bgr is None:
            clean = np.full((48, self.crop_w, 3), 255, np.uint8)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            tw = max(32, int(round(48 * w / max(1, h))))
            rgb = cv2.resize(rgb, (tw, 48), interpolation=cv2.INTER_AREA if h > 48 else cv2.INTER_LINEAR)
            clean = make_clean_target(rgb)
            if tw >= self.crop_w:
                x0 = self.rng.randint(0, tw - self.crop_w)
                clean = clean[:, x0 : x0 + self.crop_w]
            else:
                pad = np.full((48, self.crop_w, 3), 255, np.uint8)
                pad[:, :tw] = clean
                clean = pad
        deg = degrade_line(clean, self.rng)
        return (
            torch.from_numpy(deg.astype(np.float32).transpose(2, 0, 1) / 255.0),
            torch.from_numpy(clean.astype(np.float32).transpose(2, 0, 1) / 255.0),
        )


def main():
    torch.set_num_threads(4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Thu thập ảnh dòng sạch đa miền (Toán 11 + VNOnDB + UIT + VietHTR + Synth)
    manifests = [
        "/home/antigravity/flash_v4_train/dataset/toan11/train_toan11.jsonl",
        "/home/antigravity/flash_v4_train/dataset_v42/vnondb/train_vnondb.jsonl",
        "/home/antigravity/flash_v4_train/dataset_v42/uit_hwdb/train_uit.jsonl",
        "/home/antigravity/flash_v4_train/dataset/viethtr/train_viethtr.jsonl",
        "/home/antigravity/flash_v4_train/dataset_v42/synth_v2/train_synth_v2.jsonl",
    ]
    paths = []
    for mp in manifests:
        p = Path(mp)
        if p.exists():
            rows = [json.loads(l)["image"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            random.Random(46).shuffle(rows)
            paths.extend(rows[:2500])
    random.Random(46).shuffle(paths)
    print(f"[FlashClean-Tiny] collected {len(paths):,} lines", flush=True)

    ds = CleanLineDataset(paths, crop_w=256, seed=46)
    dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0, drop_last=True)

    model = FlashCleanTiny(c=24)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[FlashClean-Tiny] params={n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    max_steps = 260
    t0 = time.time()
    step = 0
    run_loss = 0.0

    model.train()
    while step < max_steps and (time.time() - t0) < 360.0:
        for x_deg, y_clean in dl:
            if step >= max_steps or (time.time() - t0) >= 360.0:
                break
            pred = model(x_deg)
            # Ink-weighted L1 (3.5x trọng số trên nét chữ & dấu thanh để không bao giờ xóa mất dấu)
            ink_w = 1.0 + 2.5 * (y_clean < 0.85).float()
            loss_pix = (torch.abs(pred - y_clean) * ink_w).mean()
            # Gradient L1 giúp nét chữ sắc cạnh
            dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
            dx_y = y_clean[:, :, :, 1:] - y_clean[:, :, :, :-1]
            dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
            dy_y = y_clean[:, :, 1:, :] - y_clean[:, :, :-1, :]
            loss_grad = 0.4 * (torch.abs(dx_p - dx_y).mean() + torch.abs(dy_p - dy_y).mean())
            loss = loss_pix + loss_grad

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            step += 1
            lr = 1.5e-4 + 0.5 * (2.5e-3 - 1.5e-4) * (1.0 + math.cos(math.pi * step / max_steps))
            for g in opt.param_groups:
                g["lr"] = lr
            run_loss += float(loss.item())
            if step % 25 == 0:
                print(f"[FlashClean step {step}/{max_steps}] loss={run_loss/25:.4f} lr={lr:.2e} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
                run_loss = 0.0

    torch.save(model.state_dict(), OUT_DIR / "flash_clean_tiny.pt")
    model.eval()

    # Export FP32 + INT8 ONNX
    out_fp32 = Path("/home/antigravity/flash_v4_train/export/flash_clean_fp32.onnx")
    out_int8 = REPO_ROOT / "05-models/flash_clean_int8.onnx"
    dummy = torch.randn(1, 3, 48, 256)
    torch.onnx.export(
        model, dummy, str(out_fp32), opset_version=17, do_constant_folding=True,
        input_names=["image"], output_names=["clean"],
        dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"}, "clean": {0: "batch", 2: "height", 3: "width"}},
        dynamo=False,
    )
    onnx.checker.check_model(str(out_fp32))

    prep = out_fp32.with_name("flash_clean_prep.onnx")
    quant_pre_process(str(out_fp32), str(prep), skip_symbolic_shape=False)
    m = onnx.load(str(prep))
    # Giữ FP32 cho intro/outro/depthwise để ảnh không bị bệt màu
    exclude = [n.name for n in m.graph.node if n.op_type == "Conv" and ("intro" in n.name or "outro" in n.name or "dw" in n.name)]
    quantize_dynamic(str(prep), str(out_int8), weight_type=QuantType.QUInt8, per_channel=True, nodes_to_exclude=exclude)
    prep.unlink(missing_ok=True)

    # Benchmark tốc độ & xuất ảnh kiểm tra trực quan trên ảnh vở ô ly thật
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 4; opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_int8), sess_options=opts, providers=["CPUExecutionProvider"])
    sha = hashlib.sha256(out_int8.read_bytes()).hexdigest()
    t1 = time.perf_counter()
    _ = sess.run(None, {"image": np.random.rand(1, 3, 48, 384).astype(np.float32)})
    ms = (time.perf_counter() - t1) * 1000
    print(f"[EXPORT FlashClean-Tiny] FP32={out_fp32.stat().st_size/1024:.1f}KB -> INT8={out_int8.stat().st_size/1024:.1f}KB ({ms:.1f} ms/line) | sha256={sha}", flush=True)

    # Lưu ảnh đối chứng trực quan trên các dòng cắt từ ảnh vở ô ly thật của người dùng
    grid_im = cv2.cvtColor(cv2.imread("/home/antigravity/upload/262c8e1d-9dda-429a-9202-f4598e3cd1d3/20261227_094422-3xwn0y.jpg"), cv2.COLOR_BGR2RGB)
    crops = [(325, 375, 160, 740), (365, 415, 160, 740), (405, 455, 160, 740), (445, 495, 160, 740), (485, 535, 160, 740)]
    strips = []
    for (y0, y1, x0, x1) in crops:
        c = grid_im[y0:y1, x0:x1]
        tw = int(round(48 * c.shape[1] / c.shape[0] / 4) * 4)
        rs = cv2.resize(c, (tw, 48), interpolation=cv2.INTER_AREA)
        inp = (rs.astype(np.float32).transpose(2, 0, 1) / 255.0)[None]
        out = np.clip(sess.run(None, {"image": inp})[0][0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
        sep = np.full((48, 6, 3), (200, 0, 0), np.uint8)
        strips.append(np.hstack([rs, sep, out]))
        strips.append(np.full((4, rs.shape[1] * 2 + 6, 3), 220, np.uint8))
    dbg = Path("/home/antigravity/flash_v4_train/pre_v44_debug/flash_clean_visual.png")
    cv2.imwrite(str(dbg), cv2.cvtColor(np.vstack(strips), cv2.COLOR_RGB2BGR))
    print("Saved visual check:", dbg, flush=True)


if __name__ == "__main__":
    main()
