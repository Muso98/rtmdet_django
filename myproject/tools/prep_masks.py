# tools/prep_masks.py
# -*- coding: utf-8 -*-
"""
Bir marta ishlaydigan tayyorlov skripti:
- masks/*.tif(f) ni o‘qiydi
- (W,H) ga resize qiladi
- binary PNG sifatida _cache_masks_resized/ ga saqlaydi
- komponentlar bo‘yicha bboxlarni hisoblaydi va _cache_bboxes/ ga .npy saqlaydi

Ishlatish:
(venv) PS> python tools/prep_masks.py --data data --size 480 480

Qo'shimcha:
(venv) PS> python tools/prep_masks.py --data data --size 416 416 --min-area 10 --overwrite
"""

from __future__ import annotations
import argparse
from pathlib import Path
from typing import List, Tuple, Optional
import sys
import os
import time

import numpy as np
import tifffile as tiff
from PIL import Image

# ---- OpenCV ixtiyoriy: bo'lsa ancha tezlashadi ----
try:
    import cv2
    _CV2_OK = True
except Exception:
    _CV2_OK = False


# ------------------------- Kichik yordamchilar -------------------------

def log(msg: str) -> None:
    print(msg, flush=True)

def to_float01(arr: np.ndarray) -> np.ndarray:
    """Har qanday dtype -> float32 [0..1] ga ishonchli normalizatsiya."""
    arr = np.asarray(arr)
    if np.issubdtype(arr.dtype, np.floating):
        x = arr.astype(np.float32, copy=False)
        m = float(np.nanmax(x)) if x.size else 1.0
        if not np.isfinite(m) or m <= 0:
            m = 1.0
        x = x / (1.0 if m <= 1.0 else m)
        return np.clip(x, 0.0, 1.0, out=x)
    elif np.issubdtype(arr.dtype, np.integer):
        # ko'p TIFFlar 16-bit bo'ladi
        info = np.iinfo(arr.dtype)
        denom = float(info.max if info.max > 0 else 255)
        x = (arr.astype(np.float32) / denom)
        return np.clip(x, 0.0, 1.0, out=x)
    else:
        x = arr.astype(np.float32)
        m = float(np.nanmax(x)) if x.size else 1.0
        if not np.isfinite(m) or m <= 0:
            m = 1.0
        x = x / m
        return np.clip(x, 0.0, 1.0, out=x)


def read_tif_mask(path: Path) -> np.ndarray:
    """Maskani [H,W] 0/1 ga keltiradi."""
    m = tiff.imread(str(path))
    m = np.asarray(m)
    if m.ndim == 3:
        # [H,W,C] yoki [C,H,W]; maksimal kanalni olamiz
        if m.shape[0] < m.shape[-1] and (m.shape[2] in (1, 3, 4) or m.shape[2] <= 4):
            m = m.max(axis=-1)
        else:
            m = m.max(axis=0)
    # 0 dan farqli hammasini 1
    m = (m > 0).astype(np.uint8, copy=False)
    return m


def mask_to_bboxes_cv(mask: np.ndarray, min_area: int = 10) -> List[Tuple[int, int, int, int]]:
    """OpenCV bilan komponent-bboxlar."""
    m = (mask > 0).astype(np.uint8, copy=False)
    num, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    boxes: List[Tuple[int, int, int, int]] = []
    for i in range(1, num):  # 0 — fon
        x, y, w, h, area = stats[i]
        if area >= min_area:
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
    return boxes


def mask_to_bboxes_np(mask: np.ndarray, min_area: int = 10) -> List[Tuple[int, int, int, int]]:
    """OpenCV bo'lmasa NumPy fallback — butun mask uchun bitta bbox (komponentlarga ajratmaydi)."""
    m = (mask > 0).astype(np.uint8, copy=False)
    ys, xs = np.where(m > 0)
    if ys.size == 0:
        return []
    x1, y1 = int(xs.min()), int(ys.min())
    x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1
    area = (x2 - x1) * (y2 - y1)
    return [(x1, y1, x2, y2)] if area >= min_area else []


def compute_bboxes(mask_resized: np.ndarray, min_area: int) -> List[Tuple[int, int, int, int]]:
    if _CV2_OK:
        return mask_to_bboxes_cv(mask_resized, min_area=min_area)
    return mask_to_bboxes_np(mask_resized, min_area=min_area)


def list_tifs(folder: Path) -> List[Path]:
    files: List[Path] = []
    for ext in ("*.tif", "*.tiff", "*.TIF", "*.TIFF"):
        files.extend(folder.glob(ext))
    files.sort()
    return files


# ------------------------------ Asosiy ishlar ------------------------------

def process_one(mask_path: Path,
                out_png_dir: Path,
                out_bbox_dir: Path,
                size_wh: Tuple[int, int],
                min_area: int,
                overwrite: bool = False) -> bool:
    """
    Bitta mask faylni (TIFF) qayta ishlash:
      - resize (W,H)
      - binar PNG saqlash
      - bboxlarni hisoblab .npy saqlash
    """
    Wt, Ht = size_wh
    stem = mask_path.stem  # masalan: 001_mask

    png_out = out_png_dir / f"{stem}_{Wt}x{Ht}.png"
    npy_out = out_bbox_dir / f"{stem}_{Wt}x{Ht}_min{min_area}.npy"

    if (not overwrite) and png_out.exists() and npy_out.exists():
        return False  # allaqachon bor

    # 1) O‘qish
    m = read_tif_mask(mask_path)  # [H,W] uint8 {0,1}

    # 2) Resize (NEAREST shart — mask buzilmasin)
    if _CV2_OK:
        m_u8 = (m * 255).astype(np.uint8, copy=False)
        m_res = cv2.resize(m_u8, (Wt, Ht), interpolation=cv2.INTER_NEAREST)
        m_res = (m_res > 127).astype(np.uint8, copy=False)
    else:
        pil = Image.fromarray((m * 255).astype(np.uint8))
        pil = pil.resize((Wt, Ht), Image.NEAREST)
        m_res = (np.asarray(pil) > 127).astype(np.uint8, copy=False)

    # 3) PNG saqlash (binary 0/255)
    png = (m_res * 255).astype(np.uint8, copy=False)
    Image.fromarray(png).save(str(png_out))

    # 4) BBoxes
    boxes = compute_bboxes(m_res, min_area=min_area)
    np.save(str(npy_out), np.array(boxes, dtype=np.int32), allow_pickle=False)

    return True


def main():
    ap = argparse.ArgumentParser(description="Precompute resized binary masks and bboxes for faster training.")
    ap.add_argument("--data", type=str, default="data",
                    help="Dataset ildizi (ichida images/ va masks/). Default: data")
    ap.add_argument("--size", type=int, nargs=2, metavar=("W", "H"), default=[480, 480],
                    help="Model kirish o'lchami (W H). Default: 480 480")
    ap.add_argument("--min-area", type=int, default=10,
                    help="Bitta komponent uchun minimal maydon (pixellar soni). Default: 10")
    ap.add_argument("--overwrite", action="store_true",
                    help="Oldingi kesh fayllar ustiga yozish.")
    ap.add_argument("--only-paired", action="store_true",
                    help="Faqat images/ bilan stemlari mos bo‘lgan maskalarni tayyorla.")
    args = ap.parse_args()

    data_root = Path(args.data).resolve()
    masks_dir = data_root / "masks"
    images_dir = data_root / "images"
    out_png_dir = data_root / "_cache_masks_resized"
    out_bbox_dir = data_root / "_cache_bboxes"

    if not masks_dir.exists():
        log(f"[X] masks/ topilmadi: {masks_dir}")
        sys.exit(1)
    if not images_dir.exists():
        log(f"[!] ogohlantirish: images/ topilmadi: {images_dir} (pair tekshiruvsiz davom etamiz)")

    out_png_dir.mkdir(parents=True, exist_ok=True)
    out_bbox_dir.mkdir(parents=True, exist_ok=True)

    Wt, Ht = int(args.size[0]), int(args.size[1])
    min_area = int(args.min_area)
    overwrite = bool(args.overwrite)
    only_paired = bool(args.only_paired)

    # Qaysi masklar?
    mask_files = list_tifs(masks_dir)
    if not mask_files:
        log(f"[X] {masks_dir} ichida .tif/.tiff topilmadi.")
        sys.exit(1)

    # Faqat paired (images/ bilan stemlari mos) bo‘lsin desangiz:
    if only_paired and images_dir.exists():
        img_stems = set(p.stem for p in list_tifs(images_dir))
        filt = []
        for m in mask_files:
            st = m.stem
            # keng tarqalgan andozalar: *_mask, *_seg, *_gt
            candidates = [st, st.replace("_mask", "_image"), st.replace("_mask", ""),
                          st.replace("_seg", "_image"), st.replace("_gt", "_image")]
            if any(c in img_stems for c in candidates):
                filt.append(m)
        mask_files = filt
        if not mask_files:
            log("[X] only-paired flag bilan mos mask topilmadi (images/ bilan nomlar mos kelmayapti).")
            sys.exit(1)

    log("-----------------------------------------------------------------")
    log(f"[prep] data root        : {data_root}")
    log(f"[prep] masks dir        : {masks_dir}")
    log(f"[prep] images dir       : {images_dir if images_dir.exists() else '(yo‘q)'}")
    log(f"[prep] out mask png dir : {out_png_dir}")
    log(f"[prep] out bbox npy dir : {out_bbox_dir}")
    log(f"[prep] target size (W,H): ({Wt},{Ht})")
    log(f"[prep] min area         : {min_area}")
    log(f"[prep] overwrite        : {overwrite}")
    log(f"[prep] only-paired      : {only_paired}")
    log(f"[prep] OpenCV           : {'OK' if _CV2_OK else 'YO‘Q (NumPy fallback)'}")
    log("-----------------------------------------------------------------")

    t0 = time.time()
    done, skipped, failed = 0, 0, 0

    for i, mpath in enumerate(mask_files, 1):
        try:
            changed = process_one(
                mpath,
                out_png_dir=out_png_dir,
                out_bbox_dir=out_bbox_dir,
                size_wh=(Wt, Ht),
                min_area=min_area,
                overwrite=overwrite,
            )
            if changed:
                done += 1
                if i % 50 == 0:
                    log(f"  [{i:05d}/{len(mask_files):05d}] processed: {mpath.name}")
            else:
                skipped += 1
        except Exception as e:
            failed += 1
            log(f"[!] Xato: {mpath.name} -> {e}")

    dt = time.time() - t0
    log("-----------------------------------------------------------------")
    log(f"[ok] Tayyor! Jami: {len(mask_files)} | Yangi: {done} | Skipped: {skipped} | Xato: {failed} | Vaqt: {dt:.1f}s")
    log("Eslatma: train_from_masks.py endi _cache_* dan o‘qisa ancha tez bo‘ladi.")
    log("-----------------------------------------------------------------")


if __name__ == "__main__":
    main()
