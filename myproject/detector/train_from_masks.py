# myproject/detector/train_from_masks.py
# -*- coding: utf-8 -*-
"""
Intel Iris (CUDA yo'q) uchun optimallashtirilgan trener:
- Qurilma: CPU (majburiy), ixtiyoriy XPU (agar torch.xpu mavjud va drayverlar bo'lsa)
- IPEX (intel-extension-for-pytorch) bo'lsa, avtomatik optimizatsiya
- BF16 (CPU/XPU) qo'llab-quvvatlansa avtomatik ishlatiladi
- Gradient accumulation, EMA, OneCycleLR, channels_last, torch.compile (agar foydali bo'lsa)
- DataLoader: avtomatik worker tanlash, persistent_workers, prefetch_factor

Muallif: Sizning RTMDet loyihangizga moslashtirilgan.
"""

import os, math, time, random, copy, platform
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim

from myproject.detector.ml.rtmdet_full import RTMDetFull
from myproject.detector.data_tif_dataset import RTMDetTifDataset
from myproject.detector.data_utils import collate_fn

# ============================== Konfiguratsiya ==============================
SEED = 42
EPOCHS = 50

# CPU uchun default xavfsiz qiymatlar; xohlasangiz oshirasiz
BATCH_SIZE = 2              # CPUda VRAM cheklanmagan, lekin RAM/kechikish sabab 2–4ni tavsiya
ACCUM_STEPS = 2             # 2..4 qilib throughputni yaxshilang (1 bo'lsa o'chadi)

# KIRISH O'LCHAMI (W,H): 320/352/384/416 — balans uchun 384 tavsiya
INPUT_SIZE = (384, 384)

# DataLoader (Windows/CPU uchun tavsiya)
AUTO_TUNE_WORKERS = True
NUM_WORKERS = 0             # AUTO_TUNE_WORKERS=True bo'lsa, pastda hisoblab qo'yamiz
PIN_MEMORY = False          # CPU uchun foydasiz, False qoldiramiz
PERSISTENT_WORKERS = True   # worker'lar qayta ishlatiladi
PREFETCH_FACTOR = 2         # NUM_WORKERS>0 bo'lsa qo'llanadi

# Freeze → Fine-tune strategiyasi (agar backbone katta bo'lsa foydali)
FREEZE_BACKBONE_EPOCHS = 6  # 0 qilinsa muzlatilmaydi

# OneCycleLR sozlamalari (CPUda ham yaxshi ishlaydi)
MAX_LR = 5e-4               # CPU uchun 3e-4..7e-4 oralig'i ko'p datasetlarda yaxshi
DIV_FACTOR = 25.0
FINAL_DIV_FACTOR = 1e3
PCT_START = 0.1

# FocalLoss sozlamalari (obj/cls uchun)
USE_FOCAL = True
FOCAL_GAMMA = 1.5
FOCAL_ALPHA = 0.25

# Grad clipping
MAX_GRAD_NORM = 2.0

# torch.compile ishlatish (CPUda har doim ham foyda bermaydi; True qilib ko'ring, sekinlashsa False qiling)
USE_TORCH_COMPILE = False
TORCH_COMPILE_MODE = "reduce-overhead"   # "default" ham mumkin

# ============================== Tizim / Qurilma ============================
def select_device():
    """
    Afzallik tartibi:
    1) XPU (agar mavjud va torch.xpu.is_available()) — Intel GPU (eksperimental)
    2) CPU — asosiy yo'l (Intel Iris bo'lgani uchun default)
    """
    if hasattr(torch, "xpu"):
        try:
            if torch.xpu.is_available():
                return "xpu"
        except Exception:
            pass
    return "cpu"

DEVICE = select_device()

def cpu_threads_tune():
    try:
        n = os.cpu_count() or 4
        torch.set_num_threads(max(1, n - 0))
        # ixtiyoriy: intraop/interop oqimlarini sozlash mumkin:
        # torch.set_num_interop_threads(max(1, n // 2))
    except Exception:
        pass

cpu_threads_tune()

# Dataloader workerlarini aniqlash
if AUTO_TUNE_WORKERS:
    try:
        cpu = os.cpu_count() or 4
        # CPU-bound pipeline: 2..6 oralig'i ko'p hollarda yaxshi
        NUM_WORKERS = min(6, max(2, cpu // 2))
    except Exception:
        NUM_WORKERS = 2

if NUM_WORKERS <= 0:
    PERSISTENT_WORKERS = False

# ============================== AMP / IPEX ================================
USE_AMP = False     # default: CPU-da AMP shart emas; quyi kod qo'llab-quvvatlansa yoqiladi
AMP_DTYPE = torch.float32

IPEX_ENABLED = False
BF16_SUPPORTED = False

def detect_bf16_support_cpu() -> bool:
    # PyTorch 2.x: torch.cpu.amp bfloat16'ni ko'p CPUlarda qo'llab-quvvatlaydi (AVX512-BF16 bo'lsa tez)
    try:
        # Hech bo'lmasa API mavjudligini tekshiramiz
        _ = torch.amp.autocast
        # BF16 arifmetikasi CPUda har doim ham tez emas, agar tizim qo'llab-quvvatlasa foydali
        # PyTorch ichida aniqlash uchun maxsus flag yo'q, ipex bo'lsa aniq bilamiz.
        return False  # default ravishda ehtiyot chorasi sifatida False; IPEX orqali tekshiramiz
    except Exception:
        return False

def try_enable_ipex(model: nn.Module, opt: optim.Optimizer):
    global IPEX_ENABLED, USE_AMP, AMP_DTYPE, BF16_SUPPORTED
    try:
        import intel_extension_for_pytorch as ipex
        IPEX_ENABLED = True
        # IPEX CPU BF16 tekshiruvi
        try:
            BF16_SUPPORTED = torch.cpu._is_bf16_supported()  # mavjud bo'lsa True
        except Exception:
            BF16_SUPPORTED = False

        dtype = torch.bfloat16 if BF16_SUPPORTED else torch.float32
        model, opt = ipex.optimize(model, optimizer=opt, dtype=dtype)
        USE_AMP = BF16_SUPPORTED  # BF16 bo'lsa amp-context foydali
        AMP_DTYPE = dtype
        print(f"[IPEX] Yoqildi. DType: {'bf16' if BF16_SUPPORTED else 'fp32'}")
        return model, opt
    except Exception as e:
        print(f"[IPEX] Topilmadi yoki yoqilmadi: {e}")
        return model, opt

# XPU (Intel GPU) uchun AMP
def xpu_amp_available() -> bool:
    if DEVICE != "xpu":
        return False
    try:
        from torch.amp import autocast as _ac  # API mavjud
        return True
    except Exception:
        return False

if DEVICE == "xpu":
    USE_AMP = xpu_amp_available()
    AMP_DTYPE = torch.bfloat16  # yoki torch.float16; BF16 odatda barqarorroq

# ============================== Setuplar ===================================
random.seed(SEED)
torch.manual_seed(SEED)
if DEVICE == "xpu":
    try:
        torch.xpu.manual_seed(SEED)
    except Exception:
        pass

# cuDNN yo'q; CPU/XPU uchun maxsus flag yo'q. compile ni keyin sinaymiz.

# ============================ Modul-darajali helper =========================
def pairing_stem_default(stem: str) -> str:
    """Windows multiprocessing uchun picklable bo‘lishi shart: modul darajasida."""
    return stem.replace("_image", "_mask")

# ============================== IoU (opsional) ==============================
def iou_xyxy(boxes1, boxes2):
    N, M = boxes1.size(0), boxes2.size(0)
    if N == 0 or M == 0:
        return torch.zeros((N, M), device=boxes1.device)
    x11, y11, x12, y12 = boxes1[:,0], boxes1[:,1], boxes1[:,2], boxes1[:,3]
    x21, y21, x22, y22 = boxes2[:,0], boxes2[:,1], boxes2[:,2], boxes2[:,3]
    inter_x1 = torch.max(x11[:, None], x21[None, :])
    inter_y1 = torch.max(y11[:, None], y21[None, :])
    inter_x2 = torch.min(x12[:, None], x22[None, :])
    inter_y2 = torch.min(y12[:, None], y22[None, :])
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter = inter_w * inter_h
    area1 = (x12 - x11).clamp(min=0) * (y12 - y11).clamp(min=0)
    area2 = (x22 - x21).clamp(min=0) * (y22 - y21).clamp(min=0)
    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-9)

# ============================== Target qurish ===============================
def build_targets(targets, out_shapes, strides, num_classes=1):
    """
    Har bir GT bbox -> markaz (cx,cy), mos pyramid darajasi (box o'lchamiga qarab),
    o'sha darajadagi grid katakchasi -> pozitif.
    """
    device = torch.device(DEVICE)
    B = len(targets)
    P = len(out_shapes)
    HW = [(H, W) for (_, _, H, W) in out_shapes]

    bbox_t, obj_t, cls_t = [], [], []
    for p in range(P):
        H, W = HW[p]
        bbox_t.append(torch.zeros((B, 4, H, W), device=device))
        obj_t.append(torch.zeros((B, 1, H, W), device=device))
        cls_t.append(torch.zeros((B, num_classes, H, W), device=device))

    def pick_level(w, h):
        s = max(w, h)
        if s < 64:   return 0   # P3 (stride=8)
        elif s < 160:return 1   # P4 (stride=16)
        else:        return 2   # P5 (stride=32)

    for b in range(B):
        tgt = targets[b]
        boxes = tgt["boxes"].to(device)  # resized (INPUT_SIZE ga mos)
        labels = tgt.get("labels", torch.zeros((boxes.size(0),), dtype=torch.long, device=device)).to(device)
        for j in range(boxes.size(0)):
            x1, y1, x2, y2 = boxes[j]
            w = (x2 - x1).clamp(min=1.)
            h = (y2 - y1).clamp(min=1.)
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            lvl = pick_level(float(w), float(h))
            stride = strides[lvl]
            H, W = HW[lvl]
            gx = int(cx / stride)
            gy = int(cy / stride)
            if gx < 0 or gy < 0 or gx >= W or gy >= H:
                continue
            tx = (cx / stride) - gx
            ty = (cy / stride) - gy
            tw = torch.log((w / stride).clamp(min=1e-4))
            th = torch.log((h / stride).clamp(min=1e-4))

            bbox_t[lvl][b, :, gy, gx] = torch.tensor([tx, ty, tw, th], device=device)
            obj_t[lvl][b, 0, gy, gx] = 1.0
            if num_classes > 0:
                c = int(labels[j].item())
                c = max(0, min(num_classes - 1, c))
                cls_t[lvl][b, c, gy, gx] = 1.0

    return bbox_t, obj_t, cls_t

# ============================== Losslar =====================================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        p = torch.sigmoid(logits)
        pt = targets * p + (1 - targets) * (1 - p)
        w = self.alpha * (1 - pt).pow(self.gamma)
        loss = w * bce
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

class DetectionLoss(nn.Module):
    def __init__(self, num_classes=1, lambda_box=5.0, lambda_obj=1.0, lambda_cls=1.0,
                 use_focal=True, focal_gamma=1.5, focal_alpha=0.25):
        super().__init__()
        self.num_classes = num_classes
        self.l1 = nn.SmoothL1Loss(reduction="mean")
        self.lambda_box = lambda_box
        self.lambda_obj = lambda_obj
        self.lambda_cls = lambda_cls
        self.use_focal = use_focal
        if use_focal:
            self.fl = FocalLoss(gamma=focal_gamma, alpha=focal_alpha, reduction='mean')
        else:
            self.bce = nn.BCEWithLogitsLoss(reduction="mean")

    def forward(self, outs, targets, strides):
        P = len(outs)
        C_total = outs[0].size(1)
        num_classes = C_total - 5

        shapes = [o.shape for o in outs]
        bbox_t, obj_t, cls_t = build_targets(targets, shapes, strides, num_classes=num_classes)

        # device-safe init (0-tensor)
        device = outs[0].device
        total_box = torch.zeros((), device=device)
        total_obj = torch.zeros((), device=device)
        total_cls = torch.zeros((), device=device)

        for p in range(P):
            o = outs[p]               # [B,C,H,W]
            pred_box = o[:, :4, :, :]
            pred_obj = o[:, 4:5, :, :]
            pred_cls = o[:, 5:, :, :]

            tb, to = bbox_t[p], obj_t[p]
            tc = cls_t[p] if num_classes > 0 else None

            pos_mask_xy = (to > 0.5).expand_as(pred_box[:, :2, :, :])
            pos_mask_wh = (to > 0.5).expand_as(pred_box[:, 2:, :, :])

            if pos_mask_xy.any():
                tx_ty = torch.sigmoid(pred_box[:, :2, :, :])
                tw_th = pred_box[:, 2:, :, :]
                l_box = self.l1(tx_ty[pos_mask_xy], tb[:, :2, :, :][pos_mask_xy]) \
                      + self.l1(tw_th[pos_mask_wh], tb[:, 2:, :, :][pos_mask_wh])
            else:
                l_box = pred_box.sum() * 0.0

            if self.use_focal:
                l_obj = self.fl(pred_obj, to)
                if num_classes > 0 and tc is not None and pred_cls.numel() > 0:
                    l_cls = self.fl(pred_cls, tc)
                else:
                    l_cls = pred_obj.sum() * 0.0
            else:
                l_obj = self.bce(pred_obj, to)
                if num_classes > 0 and tc is not None and pred_cls.numel() > 0:
                    l_cls = self.bce(pred_cls, tc)
                else:
                    l_cls = pred_obj.sum() * 0.0

            total_box = total_box + l_box
            total_obj = total_obj + l_obj
            total_cls = total_cls + l_cls

        loss = self.lambda_box * total_box + self.lambda_obj * total_obj + self.lambda_cls * total_cls
        metrics = {
            "loss": loss.detach().item(),
            "l_box": total_box.detach().item(),
            "l_obj": total_obj.detach().item(),
            "l_cls": total_cls.detach().item(),
        }
        return loss, metrics

# =============================== EMA ========================================
class ModelEMA:
    def __init__(self, model, decay=0.9999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
    @torch.no_grad()
    def update(self, model):
        d = self.decay
        msd, esd = model.state_dict(), self.ema.state_dict()
        for k in esd.keys():
            v = msd[k]
            if esd[k].dtype.is_floating_point:
                esd[k].mul_(d).add_(v, alpha=1.0 - d)
            else:
                esd[k] = v

# ============================== AMP kontekstlari ============================
def amp_context(enabled: bool, device_type: str, dtype: torch.dtype):
    """
    CPU:    torch.amp.autocast('cpu', dtype=torch.bfloat16) (agar BF16 ishlatilsa)
    XPU:    torch.amp.autocast('xpu', dtype=bf16/fp16)
    Aks holda: nullcontext()
    """
    from contextlib import nullcontext
    if not enabled:
        return nullcontext()
    try:
        if device_type == "cpu":
            # faqat BF16 ni maqsadli ishlatamiz; aks holda foydasi kam
            if dtype == torch.bfloat16:
                return torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True)
            else:
                return nullcontext()
        elif device_type == "xpu":
            return torch.amp.autocast("xpu", dtype=dtype, enabled=True)
        else:
            return nullcontext()
    except Exception:
        return nullcontext()

# ============================== Trening =====================================
def main():
    # Yo'llar
    this_file = Path(__file__).resolve()
    data_root = this_file.parents[1] / "data"        # myproject/data (images/, masks/)
    ckpt_dir  = this_file.parents[2] / "checkpoints" # rtmdet_django/checkpoints
    ckpt_dir.mkdir(exist_ok=True)

    # Dataset / DataLoader
    ds = RTMDetTifDataset(
        data_root,
        size=INPUT_SIZE,
        pairing_fn=pairing_stem_default,   # modul-darajadagi funksiya (picklable)
        use_cache=True
    )

    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=(PERSISTENT_WORKERS and NUM_WORKERS > 0),
        prefetch_factor=(PREFETCH_FACTOR if NUM_WORKERS > 0 else None),
        collate_fn=collate_fn
    )

    # Model
    model = RTMDetFull(num_classes=1, pretrained_backbone=True, device=DEVICE)

    # channels_last layout (CPUda ham ba'zan foydali, zarari yo'q)
    model = model.to(DEVICE)
    try:
        model = model.to(memory_format=torch.channels_last)
    except Exception:
        pass

    # 1-bosqich: backbone freeze (vaqtdan yutish)
    if FREEZE_BACKBONE_EPOCHS > 0:
        for p in model.backbone.parameters():
            p.requires_grad = False

    model.train()

    # Optim va scheduler
    opt = optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=1e-4)
    steps_per_epoch = max(1, len(dl))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=MAX_LR,
        epochs=EPOCHS, steps_per_epoch=steps_per_epoch,
        pct_start=PCT_START, anneal_strategy='cos',
        div_factor=DIV_FACTOR, final_div_factor=FINAL_DIV_FACTOR
    )

    # IPEX optimizatsiya (agar o'rnatilgan bo'lsa)
    if DEVICE == "cpu":
        model, opt = try_enable_ipex(model, opt)
    else:
        print("[XPU] Eksperimental rejim: barqarorlik sinov talab qiladi.")

    # AMP (CPU BF16/IPEX yoki XPU)
    use_amp_now = USE_AMP
    amp_dtype_now = AMP_DTYPE

    # torch.compile (CPU/XPU) — foyda bermasa avtomatik e'tibordan chetda qoladi
    if USE_TORCH_COMPILE:
        try:
            model = torch.compile(model, mode=TORCH_COMPILE_MODE)
            print(f"[compile] mode={TORCH_COMPILE_MODE} yoqildi.")
        except Exception as e:
            print(f"[compile] o'chirildi: {e}")

    # Criterion, EMA
    crit = DetectionLoss(
        num_classes=1,
        lambda_box=5.0, lambda_obj=1.0, lambda_cls=1.0,
        use_focal=USE_FOCAL, focal_gamma=FOCAL_GAMMA, focal_alpha=FOCAL_ALPHA
    )
    ema = ModelEMA(model, decay=0.9999)

    best_loss = float("inf")
    ema_loss = None
    ema_alpha = 0.98  # logging uchun loss EMA

    # Accumulation holati
    accum = max(1, int(ACCUM_STEPS))
    opt.zero_grad(set_to_none=True)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        running = {"loss": 0.0, "l_box": 0.0, "l_obj": 0.0, "l_cls": 0.0}

        # 2-bosqich: backbone'ni yechib, fine-tune
        if epoch == FREEZE_BACKBONE_EPOCHS + 1:
            for p in model.backbone.parameters():
                p.requires_grad = True

        for bi, (imgs, targets) in enumerate(dl, 1):
            imgs = imgs.to(DEVICE)

            # AMP konteksti (CPU BF16/IPEX yoki XPU)
            with amp_context(use_amp_now, DEVICE, amp_dtype_now):
                outs = model(imgs)
                loss, metrics = crit(outs, targets, model.strides)

                # Gradient accumulation
                loss_to_back = loss / accum

            loss_to_back.backward()

            # Stepping
            if (bi % accum == 0) or (bi == len(dl)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                opt.step()
                opt.zero_grad(set_to_none=True)
                scheduler.step()
                ema.update(model)
            else:
                # accumulation iterlarida faqat metrics loglari
                scheduler.step()

            # running stats
            for k in running:
                running[k] += metrics[k]

            # EMA loss for logging
            ema_loss = metrics['loss'] if ema_loss is None else ema_alpha*ema_loss + (1-ema_alpha)*metrics['loss']

            # Har 100 batchda qisqa log
            if bi % 100 == 0:
                lr = opt.param_groups[0]['lr']
                print(f"  [epoch {epoch:02d}] iter {bi:04d}  loss={metrics['loss']:.4f}  ema={ema_loss:.4f}  lr={lr:.2e}")

        n_iter = max(1, len(dl))
        for k in running:
            running[k] /= n_iter

        elapsed = time.time() - t0
        print(f"Epoch {epoch:02d} | time {elapsed:.1f}s | "
              f"loss={running['loss']:.4f} box={running['l_box']:.4f} obj={running['l_obj']:.4f} cls={running['l_cls']:.4f} "
              f"| lr={opt.param_groups[0]['lr']:.2e}")

        # Chekpointlar (train va EMA)
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "ema": ema.ema.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": None,  # CUDA AMP yo'q
            "best_loss": best_loss,
            "config": {
                "device": DEVICE,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "accum_steps": accum,
                "input_size": INPUT_SIZE,
                "max_lr": MAX_LR,
                "div_factor": DIV_FACTOR,
                "final_div_factor": FINAL_DIV_FACTOR,
                "pct_start": PCT_START,
                "freeze_backbone_epochs": FREEZE_BACKBONE_EPOCHS,
                "use_amp": use_amp_now,
                "amp_dtype": ("bf16" if amp_dtype_now==torch.bfloat16 else "fp32"),
                "use_focal": USE_FOCAL,
                "num_workers": NUM_WORKERS,
                "pin_memory": PIN_MEMORY,
                "persistent_workers": PERSISTENT_WORKERS,
                "prefetch_factor": PREFETCH_FACTOR,
                "ipex": IPEX_ENABLED,
                "compile": USE_TORCH_COMPILE,
            }
        }
        torch.save(state, ckpt_dir / f"rtmdet_epoch{epoch:03d}.pt")

        # Best by running loss (EMA weightlarini saqlaymiz)
        if running["loss"] < best_loss:
            best_loss = running["loss"]
            best_state = {
                "epoch": epoch,
                "model": ema.ema.state_dict(),  # EMA weights
                "best_loss": best_loss,
                "config": state["config"],
            }
            torch.save(best_state, ckpt_dir / "rtmdet_best.pt")

    print("Tayyor.")

if __name__ == "__main__":
    main()
