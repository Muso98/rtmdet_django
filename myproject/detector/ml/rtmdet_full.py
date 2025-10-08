# detector/ml/rtmdet_full.py
# -*- coding: utf-8 -*-
"""
Soddalashtirilgan RTMDet-varianti (praktikada barqaror va tez ishlash uchun patchlar bilan):
 - Universal qurilma tanlash (CPU/XPU/CUDA)
 - Universal AMP konteksti (CPU bf16 tekshiruvi bilan xavfsiz)
 - MobileNetV2 backbone, auto-tap (≈8/16/32) aniqlash
 - Depthwise fuser neck, anchor-free head
 - Decode + NMS (barqarorlashtirilgan, ixtiyoriy Top-K, CPU-NMS fallback)
 - Conv+BN fuse (dtype/device mos)
 - channels_last + torch.compile (agar mavjud bo‘lsa)

Muallif: Rustamjon Nasridinov loyihasi uchun yo‘naltirilgan.
"""
import math
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


################################################################################
# Qurilma tanlash va AMP konteksti (universal)
################################################################################

def select_device() -> torch.device:
    """Afzallik: XPU (Intel GPU) -> CUDA -> CPU"""
    if hasattr(torch, "xpu"):
        try:
            if torch.xpu.is_available():
                return torch.device("xpu")
        except Exception:
            pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _cpu_bf16_supported() -> bool:
    try:
        # PyTorch 2.0+
        return bool(getattr(torch.cpu, "is_bf16_supported", lambda: False)())
    except Exception:
        return False


def amp_context(enabled: bool, device: torch.device, dtype: Optional[torch.dtype] = None):
    """
    Universal autocast:
      - CUDA: torch.amp.autocast('cuda', dtype=...)
      - XPU : torch.amp.autocast('xpu', dtype=...)
      - CPU : torch.amp.autocast('cpu', dtype=torch.bfloat16) (faqat bf16 qo‘llansa)
    """
    from contextlib import nullcontext
    if not enabled:
        return nullcontext()

    devtype = device.type
    try:
        target = devtype
        use_dtype = dtype
        if use_dtype is None:
            if devtype in ("cuda", "xpu"):
                use_dtype = torch.float16
            else:  # cpu
                use_dtype = torch.bfloat16 if _cpu_bf16_supported() else None

        if devtype == "cpu" and use_dtype is None:
            # CPU-da bf16 bo'lmasa, AMPni umuman yoqmang (xavfsiz fallback)
            return nullcontext()

        return torch.amp.autocast(device_type=target, dtype=use_dtype, enabled=True)
    except Exception:
        return nullcontext()


################################################################################
# Basic blocks
################################################################################

class ConvBNAct(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DepthConvModule(nn.Module):
    """
    Two-path depthwise-separable conv module with residual-like sum.
    path1: DW -> PW -> BN
    path2: DW -> PW -> BN
    out = SiLU(BN1 + BN2)
    """
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        # path 1
        self.dw1 = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                             stride=stride, padding=padding, groups=in_channels, bias=False)
        self.pw1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        # path 2
        self.dw2 = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                             stride=stride, padding=padding, groups=in_channels, bias=False)
        self.pw2 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out1 = self.bn1(self.pw1(self.dw1(x)))
        out2 = self.bn2(self.pw2(self.dw2(x)))
        return self.act(out1 + out2)


################################################################################
# Utilities: MobileNetV2 loading and tap selection
################################################################################

def _load_mobilenet_v2(pretrained_backbone: bool):
    """
    Torchvision yangi API mavjud bo'lsa, shundan foydalanadi; yo'q bo'lsa eski API.
    Internet bo'lmasa ogohlantirish bilan pretrained=False ga tushadi.
    """
    try:
        from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        mob = mobilenet_v2(weights=weights)
    except Exception as e:
        print(f"[warn] MobileNetV2 weights yuklanmadi ({e}). Pretrained=False bilan davom etamiz.")
        try:
            mob = torchvision.models.mobilenet_v2(pretrained=False)
        except Exception:
            raise
    return mob


@torch.no_grad()
def _pick_backbone_taps(backbone: nn.Sequential, device: torch.device,
                        ref_size: int = 256) -> Tuple[int, int, int, List[int]]:
    """
    Backboneni bir marta forward qilib, downsample nuqtalarini aniqlaydi.
    8/16/32 ga eng yaqin bo'lgan uchta indeksni tanlaydi.
    Qaytaradi: (idx_small, idx_mid, idx_large, nominal_strides=[8,16,32])
    """
    x = torch.randn(1, 3, ref_size, ref_size, device=device)
    cur = x
    last_h, last_w = cur.shape[-2:]
    records = []  # (layer_idx, overall_stride, h, w)

    for i, layer in enumerate(backbone):
        cur = layer(cur)
        h, w = cur.shape[-2], cur.shape[-1]
        if (h < last_h) or (w < last_w):
            overall_stride = ref_size // h
            records.append((i, overall_stride, h, w))
            last_h, last_w = h, w

    if not records:
        raise RuntimeError("Backbone downsample nuqtalari topilmadi.")

    def closest_idx(target: int) -> int:
        best = min(records, key=lambda r: abs(r[1] - target))
        return best[0]

    idx_s = closest_idx(8)
    idx_m = closest_idx(16)
    idx_l = closest_idx(32)
    return idx_s, idx_m, idx_l, [8, 16, 32]


################################################################################
# RTMDet-like detector (backbone + neck + head)
################################################################################

class RTMDetFull(nn.Module):
    """
    Soddalashtirilgan, lekin to'liq RTMDet-varianti:
      - backbone: MobileNetV2 features
      - neck: DepthConvModule asosidagi top-down fuser (3 piramida darajasi)
      - head: anchor-free -> [tx, ty, tw, th, obj, class_logits...]

    Eslatma:
      • Single-class uchun num_classes=1.
      • Input: [B, C, H, W], RGB yoki grayscale (1ch qo'llab-quvvatlanadi).
      • Strides ~[8, 16, 32] (auto-picked taps).
    """
    def __init__(self,
                 num_classes: int = 1,
                 pretrained_backbone: bool = True,
                 device: Optional[str] = None,
                 freeze_backbone: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.device = torch.device(device) if isinstance(device, str) else (device or select_device())

        # ---- Backbone ----
        mob = _load_mobilenet_v2(pretrained_backbone)
        self.backbone = mob.features  # nn.Sequential

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()  # BN running stats muzlatiladi

        # Taps (indices & nominal strides)
        self.backbone.to(self.device)
        self.idx_small, self.idx_mid, self.idx_large, self.strides = _pick_backbone_taps(self.backbone, self.device)

        # Kanallarni zondlash
        with torch.no_grad():
            dummy = torch.randn(1, 3, 256, 256, device=self.device)
            c_small, c_mid, c_large = self._probe_channels(dummy)

        # Lateral unification
        self.lateral_small = ConvBNAct(c_small, 256, k=1, s=1, p=0)
        self.lateral_mid   = ConvBNAct(c_mid,   256, k=1, s=1, p=0)
        self.lateral_large = ConvBNAct(c_large, 256, k=1, s=1, p=0)

        # Neck
        self.dcm_small = DepthConvModule(256, 256)
        self.dcm_mid   = DepthConvModule(256, 256)
        self.dcm_large = DepthConvModule(256, 256)

        # Post-fusion
        self.post_small = ConvBNAct(256, 256)
        self.post_mid   = ConvBNAct(256, 256)
        self.post_large = ConvBNAct(256, 256)

        # Heads: [4 bbox] + [1 obj] + [num_classes]
        head_out = 4 + 1 + num_classes
        self.head_small = self._make_head(256, head_out)
        self.head_mid   = self._make_head(256, head_out)
        self.head_large = self._make_head(256, head_out)

        # Init
        self._init_heads(prior_prob=0.01)

        # Move model
        self.to(self.device)

    # ---- internals ----
    def _make_head(self, in_c: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            ConvBNAct(in_c, in_c, k=3, s=1, p=1),
            ConvBNAct(in_c, in_c, k=3, s=1, p=1),
            nn.Conv2d(in_c, out_ch, kernel_size=1, stride=1, padding=0)
        )

    def _init_heads(self, prior_prob: float = 0.01) -> None:
        """Kaiming init + obj/cls bias prior (stabil start)."""
        logit = -math.log((1 - prior_prob) / max(prior_prob, 1e-8))
        for head in (self.head_small, self.head_mid, self.head_large):
            for m in head.modules():
                if isinstance(m, nn.Conv2d):
                    # SiLU bilan moslik uchun 'linear' nonlinearity — xavfsiz variant
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='linear')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            last = [m for m in head.modules() if isinstance(m, nn.Conv2d)][-1]
            with torch.no_grad():
                if last.bias is None:
                    last.bias = nn.Parameter(torch.zeros(last.out_channels, device=last.weight.device))
                last.bias.zero_()
                # [tx, ty, tw, th, obj, cls...]
                last.bias[4].fill_(logit)
                if self.num_classes > 0:
                    last.bias[5:5 + self.num_classes].fill_(logit)

    def _forward_backbone_raw(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f_small = f_mid = f_large = None
        cur = x
        for i, layer in enumerate(self.backbone):
            cur = layer(cur)
            if i == self.idx_small:
                f_small = cur
            if i == self.idx_mid:
                f_mid = cur
            if i == self.idx_large:
                f_large = cur
        if any(f is None for f in (f_small, f_mid, f_large)):
            raise RuntimeError(
                f"Backbone taps not found: idx_small={self.idx_small}, idx_mid={self.idx_mid}, "
                f"idx_large={self.idx_large}. Check _pick_backbone_taps()."
            )
        return f_small, f_mid, f_large

    def _probe_channels(self, x: torch.Tensor) -> Tuple[int, int, int]:
        f_small, f_mid, f_large = self._forward_backbone_raw(x)
        return f_small.shape[1], f_mid.shape[1], f_large.shape[1]

    # ---- forward ----
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        # grayscale (1ch → 3ch)
        if x.shape[1] == 1:
            # O'qitish uchun differentiable 1x1 conv ishlatishingiz mumkin; hozircha fast repeat
            x = x.repeat(1, 3, 1, 1)

        # backbone taps
        f_small, f_mid, f_large = self._forward_backbone_raw(x)

        # lateral unify
        p_small = self.lateral_small(f_small)
        p_mid   = self.lateral_mid(f_mid)
        p_large = self.lateral_large(f_large)

        # top-down fusion
        p_large = self.dcm_large(p_large)
        p_large_up = F.interpolate(p_large, size=p_mid.shape[2:], mode='nearest')
        p_mid = self.dcm_mid(p_mid + p_large_up)

        p_mid_up = F.interpolate(p_mid, size=p_small.shape[2:], mode='nearest')
        p_small = self.dcm_small(p_small + p_mid_up)

        # post convs
        ps = self.post_small(p_small)
        pm = self.post_mid(p_mid)
        pl = self.post_large(p_large)

        # heads
        out_s = self.head_small(ps)  # [B, C, Hs, Ws]
        out_m = self.head_mid(pm)    # [B, C, Hm, Wm]
        out_l = self.head_large(pl)  # [B, C, Hl, Wl]

        return [out_s, out_m, out_l]


################################################################################
# Inference helpers (decode, NMS) — cached grid
################################################################################

_GRID_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}


def _make_grid(W: int, H: int, device: torch.device) -> torch.Tensor:
    """Cache-friendly grid: [H*W, 2] (x, y) cell indices."""
    key = (W, H, device.type)
    grid = _GRID_CACHE.get(key, None)
    if grid is None:
        gy, gx = torch.meshgrid(
            torch.arange(H, device=device),
            torch.arange(W, device=device),
            indexing="ij"
        )
        grid = torch.stack([gx, gy], dim=-1).reshape(-1, 2).float()
        _GRID_CACHE[key] = grid
    return grid


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return 1.0 / (1.0 + torch.exp(-x))


@torch.no_grad()
def decode_outputs(outputs: List[torch.Tensor],
                   strides: List[int],
                   conf_thresh: float = 0.25,
                   iou_thresh: float = 0.45,
                   max_det: int = 100) -> List[torch.Tensor]:
    """
    Args:
        outputs: list of [B, C, H, W] for each pyramid level (small, mid, large).
                 C = 4 + 1 + num_classes
        strides: list of strides matching each output (nominal [8,16,32]).
    Returns:
        detections per image: [N, 6] with (x1, y1, x2, y2, score, label)
    """
    device = outputs[0].device
    B = outputs[0].shape[0]
    dets_batch: List[torch.Tensor] = []

    for b in range(B):
        boxes_all, scores_all, labels_all = [], [], []

        for out, stride in zip(outputs, strides):
            _, C, H, W = out.shape
            out_b = out[b].permute(1, 2, 0).reshape(-1, C)   # [H*W, C]

            bbox = out_b[:, :4]           # tx, ty, tw, th
            obj  = sigmoid(out_b[:, 4])   # objectness
            cls_logits = out_b[:, 5:]     # class logits

            if cls_logits.numel() == 0:
                cls_scores = torch.ones_like(obj)
                cls_label = torch.zeros_like(obj, dtype=torch.long)
            else:
                cls_prob = sigmoid(cls_logits)
                cls_scores, cls_label = torch.max(cls_prob, dim=1)

            scores = obj * cls_scores

            # decode (anchor-free, cell-relative -> image coords)
            grid = _make_grid(W, H, device)
            tx, ty, tw, th = bbox[:, 0], bbox[:, 1], bbox[:, 2], bbox[:, 3]

            # Barqarorlashtirish (overflow/NaN dan qochish)
            tw = tw.clamp(-10, 10)
            th = th.clamp(-10, 10)

            cx = (sigmoid(tx) + grid[:, 0]) * stride
            cy = (sigmoid(ty) + grid[:, 1]) * stride
            w  = torch.exp(tw) * stride
            h  = torch.exp(th) * stride

            x1 = cx - w * 0.5
            y1 = cy - h * 0.5
            x2 = cx + w * 0.5
            y2 = cy + h * 0.5
            boxes = torch.stack([x1, y1, x2, y2], dim=1)

            # threshold
            mask = scores > conf_thresh
            if not mask.any():
                continue

            # Juda katta feature xaritalarda tezlik uchun ixtiyoriy Top-K filtrlash
            # (mask bo'yicha) — bu umumiy tezlikni sezilarli yaxshilaydi.
            masked_scores = scores[mask]
            if masked_scores.numel() > 20000:
                k = 20000
                topk_vals, topk_idx = torch.topk(masked_scores, k=k, largest=True)
                m_idx = mask.nonzero(as_tuple=False).squeeze(1)
                sel = m_idx[topk_idx]
                boxes_all.append(boxes[sel])
                scores_all.append(scores[sel])
                labels_all.append(cls_label[sel])
            else:
                boxes_all.append(boxes[mask])
                scores_all.append(scores[mask])
                labels_all.append(cls_label[mask])

        if not boxes_all:
            dets_batch.append(torch.empty((0, 6), device=device))
            continue

        boxes_all = torch.cat(boxes_all, dim=0)
        scores_all = torch.cat(scores_all, dim=0)
        labels_all = torch.cat(labels_all, dim=0)

        # NMS’ni CPU’da bajarish — torchvision CUDA build nomuvofiqligidan xoli
        boxes_cpu = boxes_all.detach().to("cpu")
        scores_cpu = scores_all.detach().to("cpu")
        keep = torchvision.ops.nms(boxes_cpu, scores_cpu, iou_thresh)
        if keep.numel() > max_det:
            keep = keep[:max_det]
        keep = keep.to(boxes_all.device)

        dets = torch.cat([
            boxes_all[keep],
            scores_all[keep, None],
            labels_all[keep].float()[:, None]
        ], dim=1)
        dets_batch.append(dets)

    return dets_batch


################################################################################
# Conv+BN fusing (inference tezlik uchun)
################################################################################

def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Conv+BN -> bitta Conv (bias=True). BN eval bo'lishi kerak (running stats ishlatiladi)."""
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=True,
        groups=conv.groups,
    ).to(conv.weight.device, dtype=conv.weight.dtype)

    w = conv.weight.clone().view(conv.out_channels, -1)
    if bn.affine:
        gamma = bn.weight.clone().to(w.dtype)
        beta  = bn.bias.clone().to(w.dtype)
    else:
        gamma = torch.ones(conv.out_channels, device=w.device, dtype=w.dtype)
        beta  = torch.zeros(conv.out_channels, device=w.device, dtype=w.dtype)

    mean = bn.running_mean.clone().to(w.dtype)
    var  = bn.running_var.clone().to(w.dtype)
    eps = bn.eps

    w_fused = (gamma / torch.sqrt(var + eps)).view(-1, 1) * w
    b_fused = beta - (gamma * mean) / torch.sqrt(var + eps)

    fused.weight.copy_(w_fused.view_as(fused.weight))
    fused.bias.copy_(b_fused)
    return fused


def fuse_model_inplace(m: nn.Module) -> nn.Module:
    """ConvBNAct'larni (Conv+BN)->Act ketma-ketligiga fuse qiladi. model.eval() dan keyin chaqiring."""
    for name, child in list(m.named_children()):
        if isinstance(child, ConvBNAct) and isinstance(child.bn, nn.BatchNorm2d):
            fused_conv = fuse_conv_bn(child.conv, child.bn)
            new = nn.Sequential(fused_conv, child.act)
            setattr(m, name, new)
        else:
            fuse_model_inplace(child)
    return m


################################################################################
# Quick self-test (universal AMP)
################################################################################

if __name__ == "__main__":
    device = select_device()
    print(f"[rtmdet_full] device: {device}")

    model = RTMDetFull(num_classes=1, pretrained_backbone=True, device=device)
    model.eval()

    # Dummy kirish (RGB va GRAY)
    x_rgb = torch.randn(1, 3, 480, 480, device=device)
    x_gray = torch.randn(1, 1, 512, 512, device=device)

    # channels_last — ko'p hollarda tezlik beradi (NHWC)
    x_rgb = x_rgb.to(memory_format=torch.channels_last)
    x_gray = x_gray.to(memory_format=torch.channels_last)
    model = model.to(memory_format=torch.channels_last)

    # AMP: CUDA/XPU -> fp16; CPU -> bf16 agar qo'llansa
    use_amp = (device.type in ("cuda", "xpu")) or (device.type == "cpu")
    dtype = torch.float16 if device.type in ("cuda", "xpu") else (torch.bfloat16 if _cpu_bf16_supported() else None)

    # torch.compile (agar mavjud bo'lsa) — PyTorch 2.x
    try:
        model = torch.compile(model)  # type: ignore[attr-defined]
    except Exception:
        pass

    ctx = amp_context(use_amp, device, dtype)
    with ctx, torch.no_grad():
        outs_rgb = model(x_rgb)
        outs_gray = model(x_gray)

    dets_rgb = decode_outputs(outs_rgb, strides=model.strides, conf_thresh=0.25, iou_thresh=0.45, max_det=100)
    dets_gray = decode_outputs(outs_gray, strides=model.strides, conf_thresh=0.25, iou_thresh=0.45, max_det=100)

    print("RGB output scales:", [tuple(o.shape) for o in outs_rgb])
    print("GRAY output scales:", [tuple(o.shape) for o in outs_gray])
    print("RGB detections:", [d.shape for d in dets_rgb])
    print("GRAY detections:", [d.shape for d in dets_gray])

    # (Optional) Fuse for inference speed-up
    model.eval()
    fuse_model_inplace(model)
    with ctx, torch.no_grad():
        outs_fused = model(x_rgb)
    dets_fused = decode_outputs(outs_fused, strides=model.strides, conf_thresh=0.25, iou_thresh=0.45, max_det=100)
    print("After fusing, output scales:", [tuple(o.shape) for o in outs_fused])
    print("Fused detections:", [d.shape for d in dets_fused])
