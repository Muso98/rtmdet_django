# -*- coding: utf-8 -*-
"""
BraTS -> RTMDet CSV Generator
-----------------------------
Rustamjon janob uchun. Bu skript BraTS ma'lumotlaridan RTMDet uchun mos
**deteksiya annotatsiyasi** (CSV) tayyorlaydi.

Ikki ish rejimi bor:
  A) NIfTI'dan to'g'ridan-to'g'ri: BraTS keis kataloglarini o'qiydi,
     dilimlaydi, oynalaydi (windowing), ixtiyoriy CLAHE qiladi, PNGga saqlaydi
     va mos keluvchi maskalardan bounding-box (WT/TC/ET) yozadi.
  B) Oldindan eksport qilingan PNG/Mask'lardan (mri_masks_toolkit.py chiqishi)
     CSV yaratadi.

Chiqish:
  out_root/
    images/           # (A rejimida) PNG slice'lar
    masks_WT/ ...     # (A rejimida) masklar
    annots.csv        # filename,x1,y1,x2,y2,class
    (ixtiyoriy) yolo_labels/   # YOLO txt format (agar --yolo yoqilsa)

Qatorlar:
 filename,x1,y1,x2,y2,class,image_w,image_h,case,modality,z,mask_type

O'rnatish:
  pip install nibabel opencv-python pillow tqdm numpy pandas

Ishga tushirish misollar:
  # A) NIfTI'dan bevosita (faqat WT bbox yozish)
  python brats_to_rtmdet_csv.py \
    --mode nifti \
    --brats_root "/path/to/BraTS2020/Training" \
    --out_root   "./rtmdet_data" \
    --modality   flair \
    --which      WT \
    --size       480x480 \
    --window     1,99 \
    --clahe      2.0,8 \
    --min-area   50 \
    --yolo

  # B) Oldindan eksport qilingan PNG/Mask'lardan (mri_masks_toolkit.py chiqishi)
  python brats_to_rtmdet_csv.py \
    --mode exported \
    --export_root "./export" \
    --which      WT \
    --min-area   50 \
    --yolo
"""

from __future__ import annotations
import os, re, argparse, json
from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

try:
    import cv2
except Exception as e:
    raise RuntimeError("OpenCV talab qilinadi: pip install opencv-python") from e

# ----------------------------- Umumiy yordamchilar -----------------------------

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def imwrite_gray_png(path: Path, img8: np.ndarray):
    Image.fromarray(img8).save(str(path))


def find_bbox_from_mask(mask8: np.ndarray, min_area: int = 10) -> Optional[Tuple[int,int,int,int]]:
    """mask8 (0/255) -> (x1,y1,x2,y2) yoki None.
    Min maydondan kichik bo'lsa None.
    """
    ys, xs = np.where(mask8 > 0)
    if xs.size == 0 or ys.size == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    if (x2 - x1 + 1) * (y2 - y1 + 1) < int(min_area):
        return None
    return (x1, y1, x2, y2)


# ----------------------------- (A) NIfTI rejimi -----------------------------

try:
    import nibabel as nib
    NIB_OK = True
except Exception:
    NIB_OK = False

MOD_KEYS = {
    # Kengaytirilgan nomlashlar (sizdagi dataset uchun):
    #  - t1c : T1-contrast (T1ce)
    #  - t1n : T1-normal (kontrastsiz)
    #  - t2f : T2-FLAIR (ba'zi tarqatmalarda FLAIR shu tarzda belgilangan)
    #  - t2w : T2-weighted
    't1':    re.compile(r"([_-])t1(?![a-z])\.nii(\.gz)?$", re.I),
    't1ce':  re.compile(r"([_-])(t1ce|t1gd|t1gdce|t1g?d?)\.nii(\.gz)?$", re.I),
    't1c':   re.compile(r"([_-])t1c\.nii(\.gz)?$", re.I),
    't1n':   re.compile(r"([_-])t1n\.nii(\.gz)?$", re.I),
    't2':    re.compile(r"([_-])t2(?![a-z])\.nii(\.gz)?$", re.I),
    't2f':   re.compile(r"([_-])t2f\.nii(\.gz)?$", re.I),
    't2w':   re.compile(r"([_-])t2w\.nii(\.gz)?$", re.I),
    'flair': re.compile(r"([_-])flair\.nii(\.gz)?$", re.I),
    'seg':   re.compile(r"([_-])seg\.nii(\.gz)?$", re.I),
}

LABEL_SETS = {
    'WT': {1,2,4},
    'TC': {1,4},
    'ET': {4},
}


def window_16bit(arr16: np.ndarray, low_p: float = 1.0, high_p: float = 99.0) -> np.ndarray:
    arr = arr16.astype(np.float32)
    lo = np.percentile(arr, low_p)
    hi = np.percentile(arr, high_p)
    if hi <= lo:
        hi = lo + 1.0
    out = (arr - lo) * (255.0 / (hi - lo))
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out


def clahe_opt(gray8: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    return clahe.apply(gray8)


def resize_gray(img8: np.ndarray, size: Tuple[int,int]) -> np.ndarray:
    return cv2.resize(img8, size, interpolation=cv2.INTER_AREA)


def find_modalities(case_dir: Path) -> Dict[str, Path]:
    files = list(case_dir.glob("*.nii")) + list(case_dir.glob("*.nii.gz"))
    found: Dict[str, Path] = {}
    for f in files:
        s = str(f)
        for k, pat in MOD_KEYS.items():
            if pat.search(s):
                # Agar bir nechta nom mos kelsa, eng aniq (uzunroq) kalitlar ustun bo'lsin
                found[k] = f
    # Alias xaritasi: foydalanuvchi 'modality' parametri bilan muqobil nomlarni ham bera olishi uchun
    # t1ce <- t1c, flair <- t2f (agar flair topilmasa t2fga tushsin), t1 <- t1n (agar t1 topilmasa t1n)
    if 't1ce' not in found and 't1c' in found:
        found['t1ce'] = found['t1c']
    if 'flair' not in found and 't2f' in found:
        found['flair'] = found['t2f']
    if 't1' not in found and 't1n' in found:
        found['t1'] = found['t1n']
    return found


def build_mask(seg2d: np.ndarray, which: str) -> np.ndarray:
    labels = LABEL_SETS[which]
    return (np.isin(seg2d, list(labels)).astype(np.uint8) * 255)


def mode_nifti_to_csv(brats_root: Path, out_root: Path, modality: str, which: Iterable[str], size: Tuple[int,int],
                       window: Tuple[float,float], clahe: Optional[Tuple[float,int]], min_area: int,
                       yolo: bool) -> Path:
    assert NIB_OK, "nibabel talab qilinadi (pip install nibabel)"
    ensure_dir(out_root)
    out_images = out_root / 'images'
    ensure_dir(out_images)
    mask_dirs = {w: out_root / f"masks_{w}" for w in which}
    for p in mask_dirs.values(): ensure_dir(p)
    if yolo:
        yolo_dir = out_root / 'yolo_labels'
        ensure_dir(yolo_dir)

    rows = []

    cases = sorted([p for p in brats_root.glob('*') if p.is_dir()])
    for case in tqdm(cases, desc=f"NIfTI->CSV ({modality},{','.join(which)})"):
        md = find_modalities(case)
        if 'seg' not in md or modality not in md:
            # print(f"[skip] {case.name}: seg/modality topilmadi")
            continue
        img3d = nib.load(str(md[modality])).get_fdata()
        seg3d = nib.load(str(md['seg'])).get_fdata()
        Z = img3d.shape[2]
        for z in range(Z):
            img = img3d[:,:,z]
            seg = seg3d[:,:,z]
            # oynalash
            if img.dtype != np.uint8:
                img8 = window_16bit(img, low_p=window[0], high_p=window[1])
            else:
                img8 = img.copy()
            if clahe is not None:
                img8 = clahe_opt(img8, clip_limit=float(clahe[0]), tile_grid=int(clahe[1]))
            img8r = resize_gray(img8, size)
            img_name = f"{case.name}_{modality}_{z:03d}.png"
            imwrite_gray_png(out_images / img_name, img8r)

            H, W = img8r.shape[:2]
            for w in which:
                m = build_mask(seg, w)
                mr = resize_gray(m, size)
                bbox = find_bbox_from_mask(mr, min_area=min_area)
                if bbox is None:
                    continue
                x1,y1,x2,y2 = bbox
                rows.append([img_name, x1,y1,x2,y2, 'tumor', W, H, case.name, modality, z, w])
                # mask saqlash ixtiyoriy (agar RTMDet faqat bboxga muhtoj bo'lsa shart emas):
                imwrite_gray_png(mask_dirs[w] / f"{case.name}_{modality}_{w}_{z:03d}.png", mr)
                # YOLO format
                if yolo:
                    cx = (x1 + x2)/2 / W
                    cy = (y1 + y2)/2 / H
                    bw = (x2 - x1)/W
                    bh = (y2 - y1)/H
                    with open((yolo_dir / (img_name.replace('.png','.txt'))), 'a') as f:
                        f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

    df = pd.DataFrame(rows, columns=[
        'filename','x1','y1','x2','y2','class','image_w','image_h','case','modality','z','mask_type'
    ])
    csv_path = out_root / 'annots.csv'
    df.to_csv(csv_path, index=False)
    return csv_path


# ----------------------------- (B) Exported rejimi -----------------------------

def parse_z_from_name(name: str) -> Optional[int]:
    m = re.search(r"_(\d{3})\.png$", name)
    return int(m.group(1)) if m else None


def mode_exported_to_csv(export_root: Path, which: str, min_area: int, yolo: bool) -> Path:
    images_dir = export_root / 'images'
    masks_dir  = export_root / f"masks_{which}"
    assert images_dir.is_dir(), f"Topilmadi: {images_dir}"
    assert masks_dir.is_dir(),  f"Topilmadi: {masks_dir}"

    rows = []
    yolo_dir = export_root / 'yolo_labels'
    if yolo:
        ensure_dir(yolo_dir)

    # mask fayllari bo'yicha yuramiz va tegishli image ni topamiz
    masks = sorted(list(masks_dir.glob('*.png')))
    for mp in tqdm(masks, desc=f"Exported->CSV ({which})"):
        name = mp.name
        # Kesish: {case}_{modality}_{which}_{zzz}.png  -> image: {case}_{modality}_{zzz}.png
        img_name = re.sub(fr"_{which}_", "_", name)
        img_path = images_dir / img_name
        if not img_path.is_file():
            # Ba'zan nom mos kelmasligi mumkin, bu holda o'tkazamiz
            # print(f"[skip] image yo'q: {img_name}")
            continue
        mask = np.array(Image.open(mp).convert('L'))
        img  = np.array(Image.open(img_path).convert('L'))
        H, W = img.shape[:2]
        bbox = find_bbox_from_mask(mask, min_area=min_area)
        if bbox is None:
            continue
        x1,y1,x2,y2 = bbox
        # meta (case, modality, z) ni taxmin qilish
        m2 = re.match(r"(.+?)_(t1ce|t1gd|t1|t2|flair)_(\d{3})\.png$", img_name, flags=re.I)
        case = m2.group(1) if m2 else 'unknown'
        modality = m2.group(2) if m2 else 'unknown'
        z = int(m2.group(3)) if m2 else (parse_z_from_name(img_name) or -1)

        rows.append([img_name, x1,y1,x2,y2, 'tumor', W, H, case, modality, z, which])

        if yolo:
            cx = (x1 + x2)/2 / W
            cy = (y1 + y2)/2 / H
            bw = (x2 - x1)/W
            bh = (y2 - y1)/H
            with open((yolo_dir / (img_name.replace('.png','.txt'))), 'a') as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

    df = pd.DataFrame(rows, columns=[
        'filename','x1','y1','x2','y2','class','image_w','image_h','case','modality','z','mask_type'
    ])
    csv_path = export_root / 'annots.csv'
    df.to_csv(csv_path, index=False)
    return csv_path


# ----------------------------- CLI -----------------------------

def parse_args():
    ap = argparse.ArgumentParser(description="BraTS -> RTMDet CSV generator")
    ap.add_argument('--mode', type=str, required=True, choices=['nifti','exported'])

    # NIfTI rejimi
    ap.add_argument('--brats_root', type=str, help='BraTS case ildizi (NIfTI)')
    ap.add_argument('--out_root', type=str, help='Chiqish ildizi (PNG/CSV)')
    ap.add_argument('--modality', type=str, default='flair', choices=['flair','t1','t1ce','t2','t1c','t1n','t2f','t2w'])
    ap.add_argument('--which', type=str, default='WT', help='Mask turi(lar)i: WT,TC,ET yoki WT,ET ...')
    ap.add_argument('--size', type=str, default='480x480', help='WxH (masalan 480x480)')
    ap.add_argument('--window', type=str, default='1,99', help='Oynalash foizlari (masalan 1,99)')
    ap.add_argument('--clahe', type=str, default=None, help='CLAHE: clip,tile (masalan 2.0,8)')

    # Exported rejimi
    ap.add_argument('--export_root', type=str, help='mri_masks_toolkit.py chiqishi ildizi')

    # Umumiy
    ap.add_argument('--min-area', type=int, default=50, help='BBox uchun minimal maydon (px)')
    ap.add_argument('--yolo', action='store_true', help='YOLO txt label yaratish')
    return ap.parse_args()


def main():
    args = parse_args()
    which_list = [s.strip() for s in args.which.split(',') if s.strip()]

    if args.mode == 'nifti':
        assert args.brats_root and args.out_root, "--brats_root va --out_root talab qilinadi (nifti rejimi)"
        W, H = [int(v) for v in args.size.lower().split('x')]
        low_p, high_p = [float(v) for v in args.window.split(',')]
        clahe = None
        if args.clahe:
            cl, tg = args.clahe.split(',')
            clahe = (float(cl), int(tg))
        csv_path = mode_nifti_to_csv(
            brats_root=Path(args.brats_root),
            out_root=Path(args.out_root),
            modality=args.modality,
            which=which_list,
            size=(W, H),
            window=(low_p, high_p),
            clahe=clahe,
            min_area=args.min_area,
            yolo=args.yolo,
        )
        print(f"[OK] CSV: {csv_path}")

    elif args.mode == 'exported':
        assert args.export_root, "--export_root talab qilinadi (exported rejimi)"
        csv_path = mode_exported_to_csv(
            export_root=Path(args.export_root),
            which=which_list[0],
            min_area=args.min_area,
            yolo=args.yolo,
        )
        print(f"[OK] CSV: {csv_path}")


if __name__ == '__main__':
    main()
