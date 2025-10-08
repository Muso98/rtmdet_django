# myproject/detector/data_utils.py
# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import List, Tuple, Dict

import os
import torch
from torch import Tensor

__all__ = ["collate_fn"]

# ------------------------------- Parametrlar --------------------------------
# Agar channels_last (NHWC) sizda tezroq bo'lsa, True qiling.
# Istasangiz muhitdan boshqarish mumkin: USE_CHANNELS_LAST=1
USE_CHANNELS_LAST: bool = os.environ.get("USE_CHANNELS_LAST", "0") == "1"

# Quti (bbox) minimal o'lchami — juda kichik shovqinlarni tashlaymiz
MIN_BOX_SIZE: float = 1.0


# ------------------------------- Helperlar ----------------------------------

def _as_float32(x: Tensor) -> Tensor:
    """Tensorni float32 ga (contiguous) o‘tkazadi."""
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    if x.dtype != torch.float32:
        x = x.to(dtype=torch.float32)
    return x.contiguous()


def _as_int64(x: Tensor) -> Tensor:
    """Tensorni int64 (long) ga o‘tkazadi."""
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    if x.dtype != torch.int64:
        x = x.to(dtype=torch.int64)
    return x.contiguous()


def _valid_and_clip_boxes(
    boxes: Tensor, H: int, W: int, min_size: float = MIN_BOX_SIZE
) -> Tensor:
    """
    Qutilarni [0..W-1]x[0..H-1] diapazonga kliplaydi va juda kichik/teskari qutilarni tashlaydi.
    Kirish: boxes [N,4] (x1,y1,x2,y2), dtype float32
    Chiqish: boxes_filtered [M,4]
    """
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4), dtype=torch.float32)

    # NaN/Inf -> xavfsiz diapazonga tushiramiz
    # posinf uchun max(H, W)-1 beramiz, shunda keyingi clamp paytida kesiladi
    boxes = torch.nan_to_num(
        boxes,
        nan=0.0,
        posinf=float(max(H, W) - 1),
        neginf=0.0
    ).to(dtype=torch.float32, non_blocking=True)

    xmax = float(W - 1)
    ymax = float(H - 1)

    x1 = boxes[:, 0].clamp_(0.0, xmax)
    y1 = boxes[:, 1].clamp_(0.0, ymax)
    x2 = boxes[:, 2].clamp_(0.0, xmax)
    y2 = boxes[:, 3].clamp_(0.0, ymax)

    # (x2>x1) va (y2>y1) hamda minimal o'lcham sharti
    w = (x2 - x1)
    h = (y2 - y1)
    keep = (w >= min_size) & (h >= min_size)

    if keep.any():
        return torch.stack([x1[keep], y1[keep], x2[keep], y2[keep]], dim=1)
    else:
        return boxes.new_zeros((0, 4), dtype=torch.float32)


# ------------------------------- Collate FN ---------------------------------

def collate_fn(
    batch: List[Tuple[Tensor, Dict[str, Tensor]]]
) -> Tuple[Tensor, List[Dict[str, Tensor]]]:
    """
    Batch collate:
      - Rasmlar: [B,3,H,W] float32 (hamma rasm bir xil o‘lchamda bo‘lishi shart).
      - Targetlar: ro‘yxat ko‘rinishida, har bir element:
          * boxes: [N,4] float32 (x1,y1,x2,y2), kliplangan va filtrlangan
          * labels: [N] int64
          * image_id: [1] int64
          * orig_size: [2] int64 (H_orig, W_orig)
          * batch_idx: [N] int64 (batch ichidagi indeks)
          * image_size: [2] int64 (H, W) — modelga kirgan o‘lcham
    """
    imgs: List[Tensor] = []
    targets_out: List[Dict[str, Tensor]] = []

    sizes_H = set()
    sizes_W = set()

    for b_idx, (img, tgt) in enumerate(batch):
        # -------------------- Rasm --------------------
        if not torch.is_tensor(img):
            raise TypeError(f"Image at batch index {b_idx} is not a Tensor.")

        img = _as_float32(img)

        # NaN/Inf guard
        if torch.isnan(img).any() or torch.isinf(img).any():
            raise ValueError(f"Image at batch index {b_idx} contains NaN/Inf.")

        if USE_CHANNELS_LAST:
            img = img.to(memory_format=torch.channels_last)

        _, H, W = img.shape
        sizes_H.add(H)
        sizes_W.add(W)
        imgs.append(img)

        # -------------------- Target --------------------
        if not isinstance(tgt, dict):
            raise TypeError(f"Target at batch index {b_idx} must be a dict.")

        boxes = tgt.get("boxes", img.new_zeros((0, 4), dtype=torch.float32))
        labels = tgt.get("labels", torch.zeros((0,), dtype=torch.int64))
        image_id = tgt.get("image_id", torch.tensor([b_idx], dtype=torch.int64))
        orig_size = tgt.get("orig_size", torch.tensor([H, W], dtype=torch.int64))

        boxes = _as_float32(boxes)
        labels = _as_int64(labels)
        image_id = _as_int64(image_id)
        orig_size = _as_int64(orig_size)

        # Shakl tekshiruvlari
        if boxes.numel() > 0:
            if boxes.dim() != 2 or boxes.size(-1) != 4:
                raise ValueError(
                    f"'boxes' must be [N,4], got shape {tuple(boxes.shape)} at batch index {b_idx}"
                )
        if labels.dim() != 1:
            raise ValueError(
                f"'labels' must be 1-D, got shape {tuple(labels.shape)} at batch index {b_idx}"
            )
        if boxes.size(0) != labels.size(0):
            raise ValueError(
                f"'labels' length must match 'boxes' (got {labels.size(0)} vs {boxes.size(0)}) at batch index {b_idx}"
            )

        # Qutilarni kliplash/filtrlash
        boxes = _valid_and_clip_boxes(boxes, H, W, MIN_BOX_SIZE)

        # Batch idx vektori
        if boxes.numel() == 0:
            batch_idx = boxes.new_empty((0,), dtype=torch.int64)
        else:
            batch_idx = torch.full((boxes.size(0),), b_idx, dtype=torch.int64)

        tgt_out: Dict[str, Tensor] = {
            "boxes": boxes,                                # [N,4] float32
            "labels": labels[: boxes.size(0)],             # [N] int64 (safety slice)
            "image_id": image_id,                          # [1] int64
            "orig_size": orig_size,                        # [2] int64
            "batch_idx": batch_idx,                        # [N] int64
            "image_size": torch.tensor([H, W], dtype=torch.int64),  # [2] int64
        }
        targets_out.append(tgt_out)

    # -------------------- Stack qilish --------------------
    if len(sizes_H) != 1 or len(sizes_W) != 1:
        raise ValueError(
            f"All images must share the same HxW for stacking; got H={sizes_H}, W={sizes_W}"
        )

    batch_imgs = torch.stack(imgs, dim=0).contiguous()  # [B,3,H,W]
    if USE_CHANNELS_LAST:
        batch_imgs = batch_imgs.to(memory_format=torch.channels_last)

    return batch_imgs, targets_out
