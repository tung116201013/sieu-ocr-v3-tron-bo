#!/usr/bin/env python3
"""
Kiến trúc Flash v4.1: FlashRepSVTR (RepSVTR/RepViT backbone + 2-layer SVTR Global Attention neck + CTC head).

- Input : [B, 3, 48, W] (RGB, normalized (x - 0.5) / 0.5)
- Output: [T, B, num_classes] (raw logits, T = W // 8, tương thích CTC loss & ONNX decode trong localOcr.ts)
- Warm-start 100% từ OpenOCR pretrained `openocr_repsvtr_ch.pth` (301 keys encoder.* + 51 keys decoder.svtr_encoder.*),
  chỉ khởi tạo mới lớp `fc: Linear(256, num_classes)`.
- Hỗ trợ `reparameterize()` để fuse RepVGGDW / Conv2D_BN / ConvBNLayer về conv đơn trước khi export ONNX.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, kaiming_normal_, ones_, trunc_normal_, zeros_


def _make_divisible(v: float, divisor: int, min_value: int | None = None) -> int:
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def make_divisible(v: float, divisor: int = 8, min_value: int | None = None, round_limit: float = 0.9) -> int:
    min_value = min_value or divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < round_limit * v:
        new_v += divisor
    return new_v


class SEModule(nn.Module):
    def __init__(
        self,
        channels: int,
        rd_ratio: float = 1.0 / 16,
        rd_channels: int | None = None,
        rd_divisor: int = 8,
        act_layer=nn.ReLU,
    ) -> None:
        super().__init__()
        if not rd_channels:
            rd_channels = make_divisible(channels * rd_ratio, rd_divisor, round_limit=0.0)
        self.fc1 = nn.Conv2d(channels, rd_channels, kernel_size=1, bias=True)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(rd_channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_se = x.mean((2, 3), keepdim=True)
        x_se = self.fc1(x_se)
        x_se = self.act(x_se)
        x_se = self.fc2(x_se)
        return x * torch.sigmoid(x_se)


class Conv2D_BN(nn.Sequential):
    def __init__(
        self,
        a: int,
        b: int,
        ks: int | tuple[int, int] = 1,
        stride: int | tuple[int, int] = 1,
        pad: int | tuple[int, int] = 0,
        dilation: int = 1,
        groups: int = 1,
        bn_weight_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.add_module("c", nn.Conv2d(a, b, ks, stride, pad, dilation, groups, bias=False))
        self.add_module("bn", nn.BatchNorm2d(b))
        constant_(self.bn.weight, bn_weight_init)
        constant_(self.bn.bias, 0)

    @torch.no_grad()
    def fuse(self) -> nn.Conv2d:
        c, bn = self._modules.values()
        w = bn.weight / (bn.running_var + bn.eps) ** 0.5
        fused_w = c.weight * w[:, None, None, None]
        fused_b = bn.bias - bn.running_mean * w
        m = nn.Conv2d(
            fused_w.size(1) * self.c.groups,
            fused_w.size(0),
            fused_w.shape[2:],
            stride=self.c.stride,
            padding=self.c.padding,
            dilation=self.c.dilation,
            groups=self.c.groups,
            device=c.weight.device,
            dtype=c.weight.dtype,
        )
        m.weight.data.copy_(fused_w)
        m.bias.data.copy_(fused_b)
        return m


class Residual(nn.Module):
    def __init__(self, m: nn.Module, drop: float = 0.0) -> None:
        super().__init__()
        self.m = m
        self.drop = drop

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.drop > 0:
            return x + self.m(x) * torch.rand(x.size(0), 1, 1, 1, device=x.device).ge_(self.drop).div(
                1 - self.drop
            ).detach()
        return x + self.m(x)

    @torch.no_grad()
    def fuse(self) -> nn.Module:
        if isinstance(self.m, Conv2D_BN):
            m = self.m.fuse()
            assert m.groups == m.in_channels
            identity = torch.ones(m.weight.shape[0], m.weight.shape[1], 1, 1, device=m.weight.device)
            identity = F.pad(identity, [1, 1, 1, 1])
            m.weight += identity
            return m
        elif isinstance(self.m, nn.Conv2d):
            m = self.m
            assert m.groups != m.in_channels
            identity = torch.ones(m.weight.shape[0], m.weight.shape[1], 1, 1, device=m.weight.device)
            identity = F.pad(identity, [1, 1, 1, 1])
            m.weight += identity
            return m
        return self


class RepVGGDW(nn.Module):
    def __init__(self, ed: int) -> None:
        super().__init__()
        self.conv = Conv2D_BN(ed, ed, 3, 1, 1, groups=ed)
        self.conv1 = nn.Conv2d(ed, ed, 1, 1, 0, groups=ed)
        self.dim = ed
        self.bn = nn.BatchNorm2d(ed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn((self.conv(x) + self.conv1(x)) + x)

    @torch.no_grad()
    def fuse(self) -> nn.Conv2d:
        conv = self.conv.fuse()
        conv1 = self.conv1

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = F.pad(conv1.weight, [1, 1, 1, 1])
        conv1_b = conv1.bias

        identity = F.pad(
            torch.ones(conv1_w.shape[0], conv1_w.shape[1], 1, 1, device=conv1_w.device, dtype=conv1_w.dtype),
            [1, 1, 1, 1],
        )

        final_conv_w = conv_w + conv1_w + identity
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)

        bn = self.bn
        w = bn.weight / (bn.running_var + bn.eps) ** 0.5
        fused_w = conv.weight * w[:, None, None, None]
        fused_b = bn.bias + (conv.bias - bn.running_mean) * w
        conv.weight.data.copy_(fused_w)
        conv.bias.data.copy_(fused_b)
        return conv


class RepViTBlock(nn.Module):
    def __init__(
        self,
        inp: int,
        hidden_dim: int,
        oup: int,
        kernel_size: int,
        stride: int | tuple[int, int],
        use_se: int,
        use_hs: int,
    ) -> None:
        super().__init__()
        self.identity = stride == 1 and inp == oup
        assert hidden_dim == 2 * inp

        if stride != 1:
            self.token_mixer = nn.Sequential(
                Conv2D_BN(inp, inp, kernel_size, stride, (kernel_size - 1) // 2, groups=inp),
                SEModule(inp, 0.25) if use_se else nn.Identity(),
                Conv2D_BN(inp, oup, ks=1, stride=1, pad=0),
            )
            self.channel_mixer = Residual(
                nn.Sequential(
                    Conv2D_BN(oup, 2 * oup, 1, 1, 0),
                    nn.GELU(),
                    Conv2D_BN(2 * oup, oup, 1, 1, 0, bn_weight_init=0),
                )
            )
        else:
            assert self.identity
            self.token_mixer = nn.Sequential(
                RepVGGDW(inp),
                SEModule(inp, 0.25) if use_se else nn.Identity(),
            )
            self.channel_mixer = Residual(
                nn.Sequential(
                    Conv2D_BN(inp, hidden_dim, 1, 1, 0),
                    nn.GELU(),
                    Conv2D_BN(hidden_dim, oup, 1, 1, 0, bn_weight_init=0),
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.channel_mixer(self.token_mixer(x))


class RepViT(nn.Module):
    def __init__(self, cfgs: list[list[Any]], in_channels: int = 3) -> None:
        super().__init__()
        self.cfgs = cfgs
        input_channel = self.cfgs[0][2]
        patch_embed = nn.Sequential(
            Conv2D_BN(in_channels, input_channel // 2, 3, 2, 1),
            nn.GELU(),
            Conv2D_BN(input_channel // 2, input_channel, 3, 2, 1),
        )
        layers: list[nn.Module] = [patch_embed]
        for k, t, c, use_se, use_hs, s in self.cfgs:
            output_channel = _make_divisible(c, 8)
            exp_size = _make_divisible(input_channel * t, 8)
            layers.append(RepViTBlock(input_channel, exp_size, output_channel, k, s, use_se, use_hs))
            input_channel = output_channel
        self.features = nn.ModuleList(layers)
        self.out_channels = self.cfgs[-1][2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for f in self.features:
            x = f(x)
        return x


def RepSVTREncoder(in_channels: int = 3) -> RepViT:
    # k, t, c, SE, HS, s
    cfgs = [
        [3, 2, 96, 1, 0, 1],
        [3, 2, 96, 0, 0, 1],
        [3, 2, 96, 0, 0, 1],
        [3, 2, 192, 0, 1, (2, 1)],
        [3, 2, 192, 1, 1, 1],
        [3, 2, 192, 0, 1, 1],
        [3, 2, 192, 1, 1, 1],
        [3, 2, 192, 0, 1, 1],
        [3, 2, 192, 1, 1, 1],
        [3, 2, 192, 0, 1, 1],
        [3, 2, 384, 0, 1, (2, 1)],
        [3, 2, 384, 1, 1, 1],
        [3, 2, 384, 0, 1, 1],
    ]
    return RepViT(cfgs, in_channels=in_channels)


class Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class ConvBNLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | list[int] = 3,
        stride: int = 1,
        padding: int | list[int] = 0,
        bias: bool = False,
        groups: int = 1,
        act=nn.GELU,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = act()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(inputs)))

    @torch.no_grad()
    def fuse(self) -> nn.Sequential:
        bn = self.norm
        w = bn.weight / (bn.running_var + bn.eps) ** 0.5
        fused_w = self.conv.weight * w[:, None, None, None]
        b_conv = self.conv.bias if self.conv.bias is not None else torch.zeros_like(bn.bias)
        fused_b = bn.bias + (b_conv - bn.running_mean) * w
        m = nn.Conv2d(
            self.conv.in_channels,
            self.conv.out_channels,
            self.conv.kernel_size,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
            bias=True,
            device=self.conv.weight.device,
            dtype=self.conv.weight.dtype,
        )
        m.weight.data.copy_(fused_w)
        m.bias.data.copy_(fused_b)
        return nn.Sequential(m, self.act)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True) -> None:
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0 and self.scale_by_keep:
            random_tensor.div_(keep_prob)
        return x * random_tensor


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer=nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x


class GlobalAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = qk_scale or self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, self.dim)
        x = self.proj_drop(self.proj(x))
        return x


class SVTRBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer=Swish,
        eps: float = 1e-5,
        prenorm: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.mixer = GlobalAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.prenorm = prenorm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.prenorm:
            x = self.norm1(x + self.drop_path(self.mixer(x)))
            x = self.norm2(x + self.drop_path(self.mlp(x)))
        else:
            x = x + self.drop_path(self.mixer(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class EncoderWithSVTR(nn.Module):
    def __init__(
        self,
        in_channels: int = 384,
        dims: int = 256,
        depth: int = 2,
        hidden_dims: int = 256,
        use_guide: bool = False,
        num_heads: int = 8,
        qkv_bias: bool = True,
        mlp_ratio: float = 2.0,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.1,
        drop_path: float = 0.0,
        kernel_size: list[int] | None = None,
        qk_scale: float | None = None,
        use_pool: bool = True,
    ) -> None:
        super().__init__()
        if kernel_size is None:
            kernel_size = [1, 3]
        self.depth = depth
        self.use_guide = use_guide
        self.use_pool = use_pool

        self.conv1 = ConvBNLayer(
            in_channels,
            in_channels // 8,
            kernel_size=kernel_size,
            padding=[kernel_size[0] // 2, kernel_size[1] // 2],
            act=Swish,
            bias=False,
        )
        self.conv2 = ConvBNLayer(in_channels // 8, hidden_dims, kernel_size=1, act=Swish, bias=False)
        self.svtr_block = nn.ModuleList(
            [
                SVTRBlock(
                    dim=hidden_dims,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    act_layer=Swish,
                    attn_drop=attn_drop_rate,
                    drop_path=drop_path,
                    eps=1e-5,
                    prenorm=False,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dims, eps=1e-6)
        self.conv3 = ConvBNLayer(hidden_dims, in_channels, kernel_size=1, act=Swish, bias=False)
        self.conv4 = ConvBNLayer(
            2 * in_channels,
            in_channels // 8,
            kernel_size=kernel_size,
            padding=[kernel_size[0] // 2, kernel_size[1] // 2],
            act=Swish,
            bias=False,
        )
        self.conv1x1 = ConvBNLayer(in_channels // 8, dims, kernel_size=1, act=Swish, bias=False)
        self.out_channels = dims
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            zeros_(m.bias)
            ones_(m.weight)
        elif isinstance(m, nn.Conv2d):
            kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def pool_h_2(self, x: torch.Tensor) -> torch.Tensor:
        x = x.mean(dim=2, keepdim=True)
        x = F.avg_pool2d(x, kernel_size=(1, 2))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_pool:
            x = self.pool_h_2(x)
        z = x.detach() if self.use_guide else x
        h = z
        z = self.conv2(self.conv1(z))
        B, C, H, W = z.shape
        z = z.flatten(2).transpose(1, 2).contiguous()
        for blk in self.svtr_block:
            z = blk(z)
        z = self.norm(z)
        z = z.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        z = self.conv3(z)
        z = torch.cat((h, z), dim=1)
        z = self.conv1x1(self.conv4(z))
        return z


def _reparameterize_module(net: nn.Module) -> None:
    for child_name, child in net.named_children():
        if hasattr(child, "fuse"):
            fused = child.fuse()
            setattr(net, child_name, fused)
            _reparameterize_module(fused)
        elif isinstance(child, nn.BatchNorm2d):
            setattr(net, child_name, nn.Identity())
        else:
            _reparameterize_module(child)


class FlashRepSVTR(nn.Module):
    """
    Flash v4.1 (RepSVTR-CTC, H=48px):
      - Input : [B, 3, 48, W] normalized (x - 0.5) / 0.5
      - Output: [T, B, num_classes] raw logits (T = W // 8)
    """

    def __init__(
        self,
        num_classes: int = 230,
        in_channels: int = 3,
        use_guide: bool = False,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.encoder = RepSVTREncoder(in_channels=in_channels)
        self.svtr_encoder = EncoderWithSVTR(
            in_channels=384,
            dims=256,
            depth=2,
            hidden_dims=256,
            use_guide=use_guide,
            num_heads=8,
            qkv_bias=True,
            mlp_ratio=2.0,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path=drop_path,
            kernel_size=[1, 3],
            use_pool=True,
        )
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)              # [B, 384, H/16, W/4] -> [B, 384, 3, W/4] for H=48
        feat = self.svtr_encoder(feat)      # [B, 256, 1, W/8]
        seq = feat.flatten(2).permute(2, 0, 1).contiguous()  # [T, B, 256]
        logits = self.fc(seq)               # [T, B, num_classes]
        return logits

    def load_openocr_pretrained(self, path: str | Path, verbose: bool = True) -> dict[str, Any]:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        sd = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt

        model_sd = self.state_dict()
        mapped: dict[str, torch.Tensor] = {}
        shape_mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
        unexpected_in_mapped: list[str] = []

        enc_cnt = 0
        svtr_cnt = 0
        for k, v in sd.items():
            if k.startswith("encoder."):
                tgt = k
                enc_cnt += 1
            elif k.startswith("decoder.svtr_encoder."):
                tgt = k[len("decoder.") :]
                svtr_cnt += 1
            else:
                continue

            if tgt not in model_sd:
                unexpected_in_mapped.append(tgt)
            elif tuple(model_sd[tgt].shape) != tuple(v.shape):
                shape_mismatches.append((tgt, tuple(v.shape), tuple(model_sd[tgt].shape)))
            else:
                mapped[tgt] = v

        if unexpected_in_mapped or shape_mismatches:
            raise RuntimeError(
                f"Pretrained mismatch! unexpected={unexpected_in_mapped}, shape_mismatches={shape_mismatches}"
            )

        res = self.load_state_dict(mapped, strict=False)
        real_missing = [
            k
            for k in res.missing_keys
            if not k.startswith("fc.") and not k.endswith(".num_batches_tracked")
        ]
        if real_missing:
            raise RuntimeError(f"Missing non-head keys after load_openocr_pretrained: {real_missing}")

        info = {
            "loaded_total": len(mapped),
            "encoder_keys": enc_cnt,
            "svtr_encoder_keys": svtr_cnt,
            "new_head_keys": [k for k in res.missing_keys if k.startswith("fc.")],
            "missing_keys": real_missing,
            "unexpected_keys": list(res.unexpected_keys),
            "shape_mismatches": shape_mismatches,
        }
        if verbose:
            print(
                f"[load_openocr_pretrained] loaded={info['loaded_total']} "
                f"(encoder={enc_cnt}, svtr_encoder={svtr_cnt}), "
                f"missing={len(real_missing)}, shape_mismatch={len(shape_mismatches)}, "
                f"new_head={info['new_head_keys']}"
            )
        return info

    def reparameterize(self) -> "FlashRepSVTR":
        self.eval()
        _reparameterize_module(self.encoder)
        _reparameterize_module(self.svtr_encoder)
        return self


def _run_self_test() -> None:
    import time

    pretrained = Path("/home/antigravity/flash_v4_train/pretrained/openocr_repsvtr_ch.pth")
    model = FlashRepSVTR(num_classes=230)
    info = model.load_openocr_pretrained(pretrained, verbose=True)
    assert info["loaded_total"] == 352
    assert len(info["missing_keys"]) == 0
    assert len(info["shape_mismatches"]) == 0

    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params (before reparam): {total_params:,} ({total_params / 1e6:.3f} M)")

    torch.manual_seed(42)
    x = torch.randn(2, 3, 48, 320)
    with torch.no_grad():
        y_before = model(x)
    print(f"Output shape for [2, 3, 48, 320]: {tuple(y_before.shape)}")
    assert y_before.shape[1] == 2 and y_before.shape[2] == 230

    model.reparameterize()
    reparam_params = sum(p.numel() for p in model.parameters())
    print(f"Total params (after reparam) : {reparam_params:,} ({reparam_params / 1e6:.3f} M)")
    with torch.no_grad():
        y_after = model(x)
    max_diff = float((y_before - y_after).abs().max().item())
    print(f"Reparameterize max diff: {max_diff:.3e}")
    assert max_diff < 1e-4, f"max_diff too large: {max_diff}"

    # CPU single-image latency benchmark
    x1 = torch.randn(1, 3, 48, 320)
    with torch.no_grad():
        for _ in range(3):
            _ = model(x1)
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(x1)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"CPU PyTorch inference [1, 3, 48, 320] (after reparam): {avg_ms:.2f} ms/line")


if __name__ == "__main__":
    _run_self_test()
