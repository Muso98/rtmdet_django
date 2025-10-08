# myproject/detector/data_tif_dataset.py
# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict, Optional, Callable

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

import tifffile as tiff
from PIL import Image, ImageOps

# ---- Optional: OpenCV bilan katta tezlik ----
try:
    import cv2
    _CV2_OK = True
except Exception:
    _CV2_OK = False


# ============================ Global sozlamalar ============================

# (ixtiyoriy) augmentatsiya (train paytida yoqiladi)
AUG_ENABLED       = False   # umumiy flag
AUG_HFLIP_PROB    = 0.5
AUG_VFLIP_PROB    = 0.2
AUG_BRIGHT_SIGMA  = 0.08    # ±8% yorqinlik
AUG_CONTR_SIGMA   = 0.08    # ±8% kontrast
AUG_NOISE_SIGMA   = 0.01    # 1% gauss shovqin

# Agar ayrim TIF'lar juda katta dinamik diapazonga ega bo'lsa, yengil stretch foydali
DEFAULT_CONTRAST_STRETCH = False   # dataset init'da override mumkin


# ============================ Yordamchi funksiyalar ============================

def _to_float01(arr: np.ndarray) -> np.ndarray:
    """
    Har qanday dtype ni xavfsiz tarzda float32 [0..1] diapazonga normalizatsiya qiladi.
    NaN/inf/bo‘sh holatlardan himoyalangan.
    """
    arr = np.asarray(arr)
    if np.issubdtype(arr.dtype, np.floating):
        x = arr.astype(np.float32, copy=False)
        if x.size == 0:
            return np.zeros_like(x, dtype=np.float32)
        m = float(np.nanmax(x))
        if not np.isfinite(m) or m <= 0:
            m = 1.0
        if m > 1.0:
            x = x / m
        return np.clip(x, 0.0, 1.0, out=x)

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        denom = float(info.max if info.max > 0 else 255.0)
        x = (arr.astype(np.float32) / denom)
        return np.clip(x, 0.0, 1.0, out=x)

    x = arr.astype(np.float32)
    if x.size == 0:
        return np.zeros_like(x, dtype=np.float32)
    m = float(np.nanmax(x))
    if not np.isfinite(m) or m <= 0:
        m = 1.0
    x = x / m
    return np.clip(x, 0.0, 1.0, out=x)


def _contrast_stretch(x: np.ndarray, p1: float = 1.0, p99: float = 99.0) -> np.ndarray:
    """Yengil kontrast stretching (kanallar bo‘yicha bir xil)."""
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    lo, hi = np.percentile(x, (p1, p99))
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        x = (x - lo) / (hi - lo)
    return np.clip(x, 0.0, 1.0, out=x)


# ================================ TIF o‘quvchi ================================

def read_tif_rgb(path: Path, apply_contrast: bool = DEFAULT_CONTRAST_STRETCH) -> np.ndarray:
    """
    TIF/TIFF ni o‘qib RGB ga keltiradi: [H, W, 3] float32 0..1.
    1) OpenCV (tez); bo‘lmasa 2) tifffile + PIL (EXIF orientation bilan).
    Formatga chidamli: 2D, HWC, CHW, 1/3/4-kanal.
    """
    arr: Optional[np.ndarray] = None

    # --- OpenCV yo'li (eng tez) ---
    if _CV2_OK:
        cv = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if cv is not None:
            if cv.ndim == 2:
                cv = np.stack([cv, cv, cv], axis=-1)
            elif cv.ndim == 3:
                if cv.shape[2] >= 3:
                    cv = cv[:, :, :3]
                cv = cv2.cvtColor(cv, cv2.COLOR_BGR2RGB)
            arr = _to_float01(cv)

    # --- tifffile + PIL fallback ---
    if arr is None:
        raw = tiff.imread(str(path))  # birinchi sahifa
        raw = np.asarray(raw)
        # [C,H,W] -> [H,W,C]
        if raw.ndim == 3 and raw.shape[0] in (1, 3, 4) and raw.shape[0] < raw.shape[-1]:
            raw = np.transpose(raw, (1, 2, 0))
        if raw.ndim == 2:
            raw = np.stack([raw, raw, raw], axis=-1)
        elif raw.ndim == 3:
            if raw.shape[-1] == 1:
                raw = np.repeat(raw, 3, axis=-1)
            elif raw.shape[-1] > 3:
                raw = raw[..., :3]
        pil = Image.fromarray(raw)
        pil = ImageOps.exif_transpose(pil)  # EXIF orientation
        arr = _to_float01(np.asarray(pil))

    if apply_contrast:
        arr = _contrast_stretch(arr)

    if arr.ndim != 3:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] > 3:
        arr = arr[..., :3]
    return np.clip(arr, 0.0, 1.0, out=arr)


def read_tif_mask(path: Path) -> np.ndarray:
    """Maskani [H,W] 0/1 ga keltiradi. 0 dan farqli barcha piksel -> 1."""
    m = tiff.imread(str(path))
    m = np.asarray(m)
    if m.ndim == 3:
        # [H,W,C] yoki [C,H,W] — maksimal kanalni olamiz
        if m.shape[0] < m.shape[-1] and (m.shape[2] in (1, 3, 4) or m.shape[2] <= 4):
            m = m.max(axis=-1)
        else:
            m = m.max(axis=0)
    return (m > 0).astype(np.uint8, copy=False)


# ============================ Mask -> BBoxes (tez) ============================

def _mask_to_bboxes_cv(mask: np.ndarray, min_area: int = 10) -> List[Tuple[int, int, int, int]]:
    """OpenCV: connected components bilan bboxlar (x1,y1,x2,y2). Juda tez va aniq."""
    m = (mask > 0).astype(np.uint8, copy=False)
    num, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    boxes: List[Tuple[int, int, int, int]] = []
    for i in range(1, num):  # 0 — fon
        x, y, w, h, area = stats[i]
        if area >= min_area:
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
    return boxes


def _mask_to_bboxes_np(mask: np.ndarray, min_area: int = 10) -> List[Tuple[int, int, int, int]]:
    """
    OpenCV bo‘lmasa: soddalashtirilgan 8-connectivity BFS.
    Katta rasmlarda sekinroq, ammo to‘liq.
    """
    m = (mask > 0).astype(np.uint8, copy=False)
    H, W = m.shape
    visited = np.zeros_like(m, dtype=np.uint8)
    boxes: List[Tuple[int, int, int, int]] = []
    neigh = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

    for y in range(H):
        for x in range(W):
            if m[y, x] == 0 or visited[y, x]:
                continue
            q = [(y, x)]
            visited[y, x] = 1
            ymin = ymax = y
            xmin = xmax = x
            area = 0
            head = 0
            while head < len(q):
                cy, cx = q[head]; head += 1
                area += 1
                ymin = min(ymin, cy); ymax = max(ymax, cy)
                xmin = min(xmin, cx); xmax = max(xmax, cx)
                for dy, dx in neigh:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < H and 0 <= nx < W and m[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = 1
                        q.append((ny, nx))
            if area >= min_area:
                boxes.append((int(xmin), int(ymin), int(xmax + 1), int(ymax + 1)))
    return boxes


def mask_to_bboxes_fast(mask: np.ndarray, min_area: int = 10) -> List[Tuple[int, int, int, int]]:
    """Mask -> komponent-bboxlar. OpenCV bo‘lsa uni, bo‘lmasa numpy BFS ishlatiladi."""
    return _mask_to_bboxes_cv(mask, min_area) if _CV2_OK else _mask_to_bboxes_np(mask, min_area)


# =========================== Mask fayl nomi qoidalari ==========================

def default_mask_candidates(stem: str) -> List[str]:
    """
    Ehtimoliy mask nomlari (stem) ro‘yxati:
      973_image -> 973_mask, 973_image -> 973_image, 973_image -> 973_image_mask,
      _seg, _gt fallbacklar.
    """
    cands: List[str] = []
    if "_image" in stem:
        cands.append(stem.replace("_image", "_mask"))
    cands += [stem, stem + "_mask"]
    if stem.lower() == "image":
        cands.append("mask")
    cands += [stem + "_seg", stem + "_gt"]
    # takrorlarni olib tashlash
    uniq, seen = [], set()
    for s in cands:
        if s not in seen:
            uniq.append(s); seen.add(s)
    return uniq


# ================================== Dataset ==================================

class RTMDetTifDataset(Dataset):
    """
    TIF/TIFF rasm + mask’dan bbox-larga asoslangan detection dataset.

    Katalog tuzilmasi:
        root_dir/
          images/*.tif(f)
          masks/*.tif(f)
          _cache_masks_resized/        (avtomatik yaratiladi)
          _cache_bboxes/               (avtomatik yaratiladi)

    Parametrlar:
        size           : (W,H) – model kirish o‘lchami
        pairing_fn     : Optional[str -> str]; masalan: lambda s: s.replace('_image','_mask')
        use_cache      : True bo‘lsa, resized mask PNG va bbox NPY keshlaridan foydalanadi
        apply_contrast : RGB ga yengil kontrast stretching (train/infer preprocess mos tursin!)
        min_area       : kichik shovqin komponentlarini filtrlash
        aug_enabled    : flip/yorqinlik/kontrast/shovqin augmentatsiya (train paytida)
    """

    CACHE_VER = "v2"  # kesh nomiga qo‘shiladi (format o‘zgarsa oshiring)

    def __init__(
        self,
        root_dir: str | Path,
        size: Tuple[int, int] = (480, 480),
        pairing_fn: Optional[Callable[[str], str]] = None,
        use_cache: bool = True,
        apply_contrast: bool = DEFAULT_CONTRAST_STRETCH,
        min_area: int = 10,
        aug_enabled: Optional[bool] = None,
    ):
        self.root = Path(root_dir)
        self.size = size  # (W,H)
        self.images_dir = self.root / "images"
        self.masks_dir = self.root / "masks"
        self.pairing_fn = pairing_fn
        self.use_cache = use_cache
        self.apply_contrast = apply_contrast
        self.min_area = int(min_area)
        self.aug_enabled = AUG_ENABLED if aug_enabled is None else bool(aug_enabled)

        # kesh papkalari
        self.cache_bboxes = self.root / "_cache_bboxes"
        self.cache_mask_png = self.root / "_cache_masks_resized"
        if self.use_cache:
            self.cache_bboxes.mkdir(exist_ok=True)
            self.cache_mask_png.mkdir(exist_ok=True)

        self.ids = self._collect_ids()

    # ------------------------------ Helperlar ------------------------------

    def _collect_ids(self) -> List[str]:
        exts = ("*.tif", "*.tiff", "*.TIF", "*.TIFF")
        imgs: List[Path] = []
        for ext in exts:
            imgs.extend(self.images_dir.glob(ext))
        imgs = sorted(imgs)
        if not imgs:
            raise FileNotFoundError(f"images/ papkasida .tif/.tiff topilmadi: {self.images_dir}")
        return [p.stem for p in imgs]

    def _find_mask_path(self, stem: str) -> Optional[Path]:
        candidates_stems: List[str]
        if self.pairing_fn is not None:
            mstem = self.pairing_fn(stem)
            candidates_stems = [mstem, mstem + "_mask"]
        else:
            candidates_stems = default_mask_candidates(stem)

        for s in candidates_stems:
            for ext in (".tif", ".tiff", ".TIF", ".TIFF"):
                p = self.masks_dir / f"{s}{ext}"
                if p.exists():
                    return p
        return None

    # ------------------------------ Augmentatsiya ---------------------------

    @staticmethod
    def _apply_brightness_contrast(img: np.ndarray, b_sigma: float, c_sigma: float) -> np.ndarray:
        # img: float32 [0..1]
        if b_sigma > 0:
            img = img + np.random.normal(0, b_sigma, size=img.shape).astype(np.float32)
        if c_sigma > 0:
            factor = 1.0 + float(np.random.normal(0, c_sigma))
            mean = img.mean(axis=(0,1), keepdims=True) if img.size else 0.0
            img = (img - mean) * factor + mean
        return np.clip(img, 0.0, 1.0, out=img)

    @staticmethod
    def _apply_noise(img: np.ndarray, sigma: float) -> np.ndarray:
        if sigma <= 0 or img.size == 0:
            return img
        noise = np.random.normal(0.0, sigma, size=img.shape).astype(np.float32)
        img = img + noise
        return np.clip(img, 0.0, 1.0, out=img)

    @staticmethod
    def _hflip(img: np.ndarray, mask: np.ndarray, boxes: List[Tuple[int,int,int,int]]
               ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int,int,int,int]]]:
        H, W = mask.shape
        img = np.ascontiguousarray(img[:, ::-1, :])
        mask = np.ascontiguousarray(mask[:, ::-1])
        out: List[Tuple[int,int,int,int]] = []
        for x1,y1,x2,y2 in boxes:
            out.append((W - x2, y1, W - x1, y2))
        return img, mask, out

    @staticmethod
    def _vflip(img: np.ndarray, mask: np.ndarray, boxes: List[Tuple[int,int,int,int]]
               ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int,int,int,int]]]:
        H, W = mask.shape
        img = np.ascontiguousarray(img[::-1, :, :])
        mask = np.ascontiguousarray(mask[::-1, :])
        out: List[Tuple[int,int,int,int]] = []
        for x1,y1,x2,y2 in boxes:
            out.append((x1, H - y2, x2, H - y1))
        return img, mask, out

    def _maybe_augment(self, img: np.ndarray, mask: np.ndarray, boxes: List[Tuple[int,int,int,int]]
                       ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int,int,int,int]]]:
        if not self.aug_enabled:
            return img, mask, boxes
        if np.random.rand() < AUG_HFLIP_PROB:
            img, mask, boxes = self._hflip(img, mask, boxes)
        if np.random.rand() < AUG_VFLIP_PROB:
            img, mask, boxes = self._vflip(img, mask, boxes)
        img = self._apply_brightness_contrast(img, AUG_BRIGHT_SIGMA, AUG_CONTR_SIGMA)
        img = self._apply_noise(img, AUG_NOISE_SIGMA)
        return img, mask, boxes

    # ------------------------------ PyTorch API -----------------------------

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Qaytaradi:
          img_t : [3,H,W] float32 0..1
          target: {
            "boxes": [N,4] float32 (x1,y1,x2,y2),
            "labels": [N] long (1 sinf → hammasi 0),
            "orig_size": [2] long (H_orig, W_orig),
            "image_id": [1] long
          }
        """
        stem = self.ids[idx]

        # --- Rasm yo‘lini topish (.tif/.tiff) ---
        img_path: Optional[Path] = None
        for ext in (".tif", ".tiff", ".TIF", ".TIFF"):
            p = self.images_dir / f"{stem}{ext}"
            if p.exists():
                img_path = p
                break
        if img_path is None:
            raise FileNotFoundError(f"Rasm topilmadi: {stem}.tif(f) -> {self.images_dir}")

        # --- Mask yo‘li ---
        mask_path = self._find_mask_path(stem)
        if mask_path is None:
            raise FileNotFoundError(
                f"Mask topilmadi: {img_path.name} -> {self.masks_dir} ichida mos nom yo‘q "
                f"(stem='{stem}', pairing_fn={self.pairing_fn is not None})"
            )

        # --- RGB o‘qish va resize ---
        img = read_tif_rgb(img_path, apply_contrast=self.apply_contrast)  # [H,W,3] 0..1
        H_orig, W_orig = img.shape[:2]
        Wt, Ht = self.size

        if _CV2_OK:
            img_u8 = (img * 255.0).astype(np.uint8)
            img_res = cv2.resize(img_u8, (Wt, Ht), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            backend = "cv2"
        else:
            img_pil = Image.fromarray((img * 255.0).astype(np.uint8)).resize((Wt, Ht), Image.BILINEAR)
            img_res = np.asarray(img_pil).astype(np.float32) / 255.0
            backend = "np"

        # --- MASK: resized PNG kesh (eng katta tezlik foydasi) ---
        cache_mask_png = self.cache_mask_png / f"{stem}_{Wt}x{Ht}.png"
        if self.use_cache and cache_mask_png.exists():
            if _CV2_OK:
                msk_res = (cv2.imread(str(cache_mask_png), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
            else:
                msk_res = Image.open(cache_mask_png).convert("L")
                msk_res = (np.asarray(msk_res) > 127).astype(np.uint8)
        else:
            msk = read_tif_mask(mask_path)
            if _CV2_OK:
                msk_res = cv2.resize(msk.astype(np.uint8), (Wt, Ht), interpolation=cv2.INTER_NEAREST)
            else:
                msk_pil = Image.fromarray((msk * 255).astype(np.uint8)).resize((Wt, Ht), Image.NEAREST)
                msk_res = np.asarray(msk_pil)
            msk_res = (msk_res > 127).astype(np.uint8)
            if self.use_cache:
                try:
                    if _CV2_OK:
                        cv2.imwrite(str(cache_mask_png), msk_res * 255)
                    else:
                        Image.fromarray((msk_res * 255).astype(np.uint8)).save(cache_mask_png)
                except Exception:
                    # kesh yozish majburiy emas
                    pass

        # --- BBoxes (kesh bilan) ---
        boxes: List[Tuple[int, int, int, int]]
        cache_npy = None
        if self.use_cache:
            cache_npy = self.cache_bboxes / (
                f"{stem}_{self.CACHE_VER}_{Wt}x{Ht}"
                f"_min{self.min_area}_c{int(self.apply_contrast)}_{backend}.npy"
            )

        if self.use_cache and cache_npy.exists():
            arr = np.load(str(cache_npy), allow_pickle=False)
            boxes = [tuple(map(int, b)) for b in arr.tolist()]
        else:
            boxes = mask_to_bboxes_fast(msk_res, min_area=self.min_area)
            if self.use_cache:
                try:
                    np.save(str(cache_npy), np.array(boxes, dtype=np.int32), allow_pickle=False)
                except Exception:
                    pass

        # --- (ixtiyoriy) augmentatsiya ---
        if self.aug_enabled and len(boxes) > 0:
            img_res, msk_res, boxes = self._maybe_augment(img_res, msk_res, boxes)

        # --- Tensorlar ---
        # [H,W,3] -> [3,H,W]
        img_t = torch.from_numpy(img_res).permute(2, 0, 1).contiguous().float()

        if len(boxes) == 0:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.long)
        else:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.zeros((boxes_t.size(0),), dtype=torch.long)  # 1 sinf → 0

        target: Dict[str, Tensor] = {
            "boxes": boxes_t,                               # [N,4] (x1,y1,x2,y2)
            "labels": labels_t,                             # [N]
            "orig_size": torch.tensor([H_orig, W_orig], dtype=torch.int64),
            "image_id": torch.tensor([idx], dtype=torch.int64),
        }
        return img_t, target
