# myproject/detector/train_from_csv.py
# -*- coding: utf-8 -*-
"""
BraTS -> RTMDetFull (deteksiya) CSV pipeline uchun to'liq trener.
- CSV format: filename,x1,y1,x2,y2,class,image_w,image_h,case,modality,z,mask_type
- PNG rasmlar: --images papkada (masalan: M:\BraTS_out_t2f\images)
- Checkpointlar: <--outdir>/checkpoints/
- Debug pred:    <--outdir>/debug_preds/

Optimlar: OneCycleLR, grad-accum, EMA, (ixtiyoriy) IPEX BF16 AMP, channels_last
Muallif: sizning RTMDet loyihangiz uchun tayyorlangan.
"""
from __future__ import annotations
import os, csv, math, time, copy, argparse
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ---- RTMDetFull import (har ikki yo'lga urinamiz) ----
try:
    from myproject.detector.ml.rtmdet_full import RTMDetFull, decode_outputs
except Exception:
    from detector.ml.rtmdet_full import RTMDetFull, decode_outputs  # noqa

# ===================== Dataset & collate =====================

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)

class BraTSCsvDetDataset(Dataset):
    """
    CSV ni filename bo'yicha guruhlab, har rasm uchun (boxes, labels) qaytaradi.
    Tumor uchun label=0 (single-class).
    """
    def __init__(self, images_dir: str, csv_path: str):
        self.images_dir = Path(images_dir)
        assert self.images_dir.is_dir(), f"Images topilmadi: {self.images_dir}"

        rows = pd.read_csv(csv_path)
        assert 'filename' in rows.columns, "CSV format noto'g'ri: 'filename' ustuni yo'q"
        by_name: Dict[str, pd.DataFrame] = dict(tuple(rows.groupby('filename')))

        self.items: List[Dict[str, Any]] = []
        for name, df in by_name.items():
            boxes = df[['x1','y1','x2','y2']].values.astype(np.float32)
            labels = np.zeros((boxes.shape[0],), dtype=np.int64)  # tumor->0
            self.items.append({
                "path": (self.images_dir / name).as_posix(),
                "boxes": boxes,
                "labels": labels,
                "name": name,
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        # rasm
        from PIL import Image
        img = Image.open(it["path"]).convert("RGB")
        img = np.array(img).astype(np.float32) / 255.0  # [H,W,3]
        x = torch.from_numpy(img).permute(2,0,1)        # [3,H,W]
        x = (x - IMAGENET_MEAN) / IMAGENET_STD

        boxes = torch.from_numpy(it["boxes"])     # [N,4] xyxy (PNG pikselida)
        labels = torch.from_numpy(it["labels"])   # [N]   (0)
        return x, boxes, labels, it["name"]

def collate_fn(batch):
    xs, bxs, lbs, names = zip(*batch)
    return torch.stack(xs, dim=0), list(bxs), list(lbs), list(names)

# ===================== Loss & targets =====================

def build_targets_single(img_w: int, img_h: int, boxes: torch.Tensor,
                         strides: List[int], fmap_shapes: List[tuple[int,int]],
                         device: torch.device, num_classes: int = 1):
    """
    Har pyramid darajasi uchun [H,W] gridga targetlar.
    Bitta bbox -> markaz cell pozitif.
    """
    targets = []
    for (stride, (H, W)) in zip(strides, fmap_shapes):
        t = {
            'mask': torch.zeros((H, W), dtype=torch.bool, device=device),
            'tx':   torch.zeros((H, W), dtype=torch.float32, device=device),
            'ty':   torch.zeros((H, W), dtype=torch.float32, device=device),
            'tw':   torch.zeros((H, W), dtype=torch.float32, device=device),
            'th':   torch.zeros((H, W), dtype=torch.float32, device=device),
            'obj':  torch.zeros((H, W), dtype=torch.float32, device=device),
        }
        if num_classes > 0:
            t['cls'] = torch.zeros((H, W), dtype=torch.float32, device=device)
        targets.append(t)

    def pick_level(w, h):
        s = max(w, h)
        # simple heuristic: 8 / 16 / 32
        if s < 64:   return 0
        elif s < 160:return 1
        else:        return 2

    for j in range(boxes.size(0)):
        x1,y1,x2,y2 = boxes[j]
        w = (x2 - x1).clamp(min=1.)
        h = (y2 - y1).clamp(min=1.)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        lvl = pick_level(float(w), float(h))
        stride = strides[lvl]
        H, W = fmap_shapes[lvl]
        gx = int(cx // stride)
        gy = int(cy // stride)
        if gx < 0 or gy < 0 or gx >= W or gy >= H:
            continue
        offx = (cx / stride) - gx
        offy = (cy / stride) - gy
        tx = torch.logit(torch.tensor(offx, device=device).clamp(1e-6, 1-1e-6))
        ty = torch.logit(torch.tensor(offy, device=device).clamp(1e-6, 1-1e-6))
        tw = torch.log((w / stride).clamp(min=1e-6))
        th = torch.log((h / stride).clamp(min=1e-6))

        t = targets[lvl]
        t['mask'][gy, gx] = True
        t['tx'][gy, gx] = tx
        t['ty'][gy, gx] = ty
        t['tw'][gy, gx] = tw
        t['th'][gy, gx] = th
        t['obj'][gy, gx] = 1.0
        if num_classes > 0:
            t['cls'][gy, gx] = 1.0

    return targets

class FocalLoss(nn.Module):
    def __init__(self, gamma=1.5, alpha=0.25, reduction='mean'):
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
        if self.reduction == 'mean': return loss.mean()
        if self.reduction == 'sum':  return loss.sum()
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
        self.fl = FocalLoss(gamma=focal_gamma, alpha=focal_alpha, reduction='mean') if use_focal else None
        self.bce = nn.BCEWithLogitsLoss(reduction="mean")

    def forward(self, outs, targets, strides):
        """
        outs: [P] each [B,C,H,W] (C=4+1+num_classes)
        targets: list len=B; har biri per-level dictlar bilan
        """
        P = len(outs)
        device = outs[0].device
        total_box = torch.zeros((), device=device)
        total_obj = torch.zeros((), device=device)
        total_cls = torch.zeros((), device=device)

        B = outs[0].shape[0]
        # fmap shapes
        fmap_shapes = [(o.shape[2], o.shape[3]) for o in outs]

        # build per-image targets once
        all_tgts = []
        for b in range(B):
            boxes = targets[b]['boxes']
            all_tgts.append(build_targets_single(
                img_w=fmap_shapes[0][1]*strides[0], img_h=fmap_shapes[0][0]*strides[0],
                boxes=boxes, strides=strides, fmap_shapes=fmap_shapes,
                device=device, num_classes=self.num_classes
            ))

        for lvl in range(P):
            o = outs[lvl]                  # [B,C,H,W]
            pred_box = o[:, :4, :, :]
            pred_obj = o[:, 4:5, :, :]
            pred_cls = o[:, 5:, :, :] if self.num_classes>0 else None

            # concat batch into one plane for simplicity
            H, W = o.shape[2], o.shape[3]
            # stacks
            tx_ty_tgt = []; tw_th_tgt = []
            tx_ty_prd = []; tw_th_prd = []
            obj_tgt = []; obj_prd = []
            cls_tgt = []; cls_prd = []

            for b in range(B):
                t = all_tgts[b][lvl]
                m = t['mask']
                if m.any():
                    tx_ty_tgt.append(torch.stack([t['tx'][m], t['ty'][m]], dim=1))
                    tw_th_tgt.append(torch.stack([t['tw'][m], t['th'][m]], dim=1))
                    tx_ty_prd.append(torch.stack([torch.sigmoid(pred_box[b,0][m]),
                                                  torch.sigmoid(pred_box[b,1][m])], dim=1))
                    tw_th_prd.append(torch.stack([pred_box[b,2][m], pred_box[b,3][m]], dim=1))
                obj_tgt.append(t['obj'].reshape(-1))
                obj_prd.append(pred_obj[b,0].reshape(-1))
                if self.num_classes>0:
                    cls_tgt.append(t['cls'].reshape(-1))
                    cls_prd.append(pred_cls[b,0].reshape(-1))

            # stack & losses
            if len(tx_ty_tgt):
                tx_ty_tgt = torch.cat(tx_ty_tgt, dim=0); tx_ty_prd = torch.cat(tx_ty_prd, dim=0)
                tw_th_tgt = torch.cat(tw_th_tgt, dim=0); tw_th_prd = torch.cat(tw_th_prd, dim=0)
                l_box = self.l1(tx_ty_prd, tx_ty_tgt) + self.l1(tw_th_prd, tw_th_tgt)
            else:
                l_box = pred_box.sum() * 0.0

            obj_tgt = torch.cat(obj_tgt, dim=0); obj_prd = torch.cat(obj_prd, dim=0)
            if self.use_focal:
                l_obj = self.fl(obj_prd, obj_tgt)
            else:
                l_obj = self.bce(obj_prd, obj_tgt)

            if self.num_classes>0:
                cls_tgt = torch.cat(cls_tgt, dim=0); cls_prd = torch.cat(cls_prd, dim=0)
                l_cls = self.fl(cls_prd, cls_tgt) if self.use_focal else self.bce(cls_prd, cls_tgt)
            else:
                l_cls = pred_box.sum()*0.0

            total_box = total_box + l_box
            total_obj = total_obj + l_obj
            total_cls = total_cls + l_cls

        loss = 5.0*total_box + 1.0*total_obj + 1.0*total_cls
        metrics = {
            "loss": loss.detach().item(),
            "l_box": total_box.detach().item(),
            "l_obj": total_obj.detach().item(),
            "l_cls": total_cls.detach().item(),
        }
        return loss, metrics

# ===================== EMA =====================

class ModelEMA:
    def __init__(self, model, decay=0.9999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters(): p.requires_grad_(False)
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

# ===================== AMP / IPEX helpers =====================

def try_enable_ipex(model: nn.Module, opt: torch.optim.Optimizer):
    try:
        import intel_extension_for_pytorch as ipex
        # BF16 bor-yo'qligi
        try:
            bf16 = torch.cpu._is_bf16_supported()
        except Exception:
            bf16 = False
        dtype = torch.bfloat16 if bf16 else torch.float32
        model, opt = ipex.optimize(model, optimizer=opt, dtype=dtype)
        print(f"[IPEX] Enabled. dtype={'bf16' if bf16 else 'fp32'}")
        return model, opt, bf16
    except Exception as e:
        print(f"[IPEX] Not enabled: {e}")
        return model, opt, False

def amp_context(enabled: bool, device: torch.device, dtype: torch.dtype):
    from contextlib import nullcontext
    if not enabled: return nullcontext()
    try:
        target = device.type
        return torch.amp.autocast(target, dtype=dtype, enabled=True)
    except Exception:
        return nullcontext()

# ===================== Trainer =====================

def parse_args():
    ap = argparse.ArgumentParser(description="RTMDetFull trainer (CSV)")
    ap.add_argument("--images", type=str, required=True, help="PNG rasmlar papkasi (e.g., M:\\BraTS_out_t2f\\images)")
    ap.add_argument("--csv",    type=str, required=True, help="annots_train.csv (yoki annots.csv)")
    ap.add_argument("--outdir", type=str, required=True, help="Chiqish ildizi (debug_preds/checkpoints shu yerda)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch",  type=int, default=4)
    ap.add_argument("--accum",  type=int, default=2)
    ap.add_argument("--lr",     type=float, default=5e-4)
    ap.add_argument("--workers",type=int, default=4)
    ap.add_argument("--freeze_backbone_ep", type=int, default=6)
    ap.add_argument("--compile", action="store_true", help="torch.compile() yoqish (CPUda ba'zan foyda bermaydi)")
    return ap.parse_args()

def main():
    args = parse_args()
    out_root = Path(args.outdir)
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_root / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    # Device (CUDA yo'q deb faraz; bo'lsa ham ishlaydi)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device: {device}")

    # Data
    ds = BraTSCsvDetDataset(args.images, args.csv)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, pin_memory=(device.type=='cuda'),
                    collate_fn=collate_fn, drop_last=True)

    # Model
    model = RTMDetFull(num_classes=1, pretrained_backbone=True, device=device)
    model = model.to(device)
    try:
        model = model.to(memory_format=torch.channels_last)
    except Exception:
        pass

    # Freeze backbone (warm-up)
    if args.freeze_backbone_ep > 0:
        for p in model.backbone.parameters():
            p.requires_grad = False

    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=1e-4)

    # IPEX (CPU) — ixtiyoriy
    amp_enabled = False
    amp_dtype = torch.float32
    if device.type == 'cpu':
        model, opt, bf16 = try_enable_ipex(model, opt)
        amp_enabled = bf16
        amp_dtype = torch.bfloat16

    # torch.compile (ixtiyoriy)
    if args.compile:
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("[compile] enabled.")
        except Exception as e:
            print(f"[compile] disabled: {e}")

    # OneCycleLR
    steps_per_epoch = max(1, len(dl))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr,
        epochs=args.epochs, steps_per_epoch=steps_per_epoch,
        pct_start=0.1, anneal_strategy='cos',
        div_factor=25.0, final_div_factor=1e3
    )

    # Loss & EMA
    crit = DetectionLoss(num_classes=1, lambda_box=5.0, lambda_obj=1.0, lambda_cls=1.0,
                         use_focal=True, focal_gamma=1.5, focal_alpha=0.25)
    ema = ModelEMA(model, decay=0.9999)
    best_loss = float('inf')

    # strides va fmap shape (bir marta aniqlaymiz)
    with torch.no_grad():
        x0 = torch.zeros(1,3,480,480, device=device)
        o0 = model(x0)
        fmap_shapes = [(o.shape[2], o.shape[3]) for o in o0]  # (H,W)
    strides = model.strides  # [8,16,32] kabi

    accum = max(1, int(args.accum))
    opt.zero_grad(set_to_none=True)

    for ep in range(1, args.epochs+1):
        # unfreeze
        if ep == args.freeze_backbone_ep + 1:
            for p in model.backbone.parameters():
                p.requires_grad = True

        run = {"loss":0.0,"l_box":0.0,"l_obj":0.0,"l_cls":0.0}
        t0 = time.time()
        for bi, (imgs, boxes_list, labels_list, names) in enumerate(dl, 1):
            imgs = imgs.to(device, non_blocking=True)

            # targets list (B element)
            targets = [{"boxes": boxes_list[i].to(device), "labels": labels_list[i].to(device)}
                       for i in range(len(boxes_list))]

            with amp_context(amp_enabled, device, amp_dtype):
                outs = model(imgs)
                # DetectionLoss ichida build_targets_single chaqiriladi
                loss, logs = crit(outs, targets, strides)

            (loss/accum).backward()

            if (bi % accum == 0) or (bi == len(dl)):
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)
            scheduler.step()

            for k in run: run[k] += logs[k]

            if bi % 100 == 0:
                print(f"  [ep {ep:02d}] it {bi:04d}/{len(dl)} loss={logs['loss']:.4f} "
                      f"box={logs['l_box']:.4f} obj={logs['l_obj']:.4f} cls={logs['l_cls']:.4f} "
                      f"lr={opt.param_groups[0]['lr']:.2e}")

        n = max(1, len(dl))
        for k in run: run[k] /= n
        print(f"Epoch {ep:02d} | time {time.time()-t0:.1f}s | "
              f"loss={run['loss']:.4f} box={run['l_box']:.4f} obj={run['l_obj']:.4f} cls={run['l_cls']:.4f} "
              f"| lr={opt.param_groups[0]['lr']:.2e}")

        # ckpt
        state = {
            "epoch": ep,
            "model": model.state_dict(),
            "ema": ema.ema.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_loss": best_loss,
            "config": {
                "images": str(args.images),
                "csv": str(args.csv),
                "epochs": args.epochs,
                "batch": args.batch,
                "accum": accum,
                "lr": args.lr,
                "workers": args.workers,
            }
        }
        torch.save(state, ckpt_dir / f"rtmdet_epoch{ep:03d}.pt")

        if run["loss"] < best_loss:
            best_loss = run["loss"]
            best_state = {
                "epoch": ep,
                "model": ema.ema.state_dict(),
                "best_loss": best_loss,
                "config": state["config"],
            }
            torch.save(best_state, ckpt_dir / "rtmdet_best.pt")

    print("[train] done.")

    # ------------- quick debug inference -------------
    try:
        import cv2
        model.eval()
        dbg = out_root / "debug_preds"
        dbg.mkdir(exist_ok=True)
        with torch.no_grad(), amp_context(amp_enabled, device, amp_dtype):
            for i in range(min(8, len(ds))):
                x, _, _, name = ds[i]
                x = x.unsqueeze(0).to(device)
                outs = model(x)
                dets = decode_outputs(outs, strides=strides,
                                      conf_thresh=0.25, iou_thresh=0.45, max_det=50)[0]
                img = cv2.imread(str(Path(args.images)/name))
                if img is None: continue
                for (x1,y1,x2,y2,score,cls) in dets.detach().cpu().numpy():
                    cv2.rectangle(img, (int(x1),int(y1)), (int(x2),int(y2)), (0,0,255), 2)
                    cv2.putText(img, f"{score:.2f}", (int(x1), max(10,int(y1)-4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)
                cv2.imwrite(str(dbg / f"pred_{name}"), img)
        print(f"[debug] saved to: {dbg}")
    except Exception as e:
        print(f"[debug] skip drawing (cv2?): {e}")

if __name__ == "__main__":
    main()
