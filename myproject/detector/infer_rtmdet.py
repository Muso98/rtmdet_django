# myproject/detector/infer_rtmdet.py
# -*- coding: utf-8 -*-
"""
Inferensiya moduli: RTMDetFull + decode_outputs
- TIF/TIFF o‘qish: read_tif_rgb (0..1 float, RGB)
- Resize: train dagi INPUT_SIZE ga mos (416x416)
- Qurilma: CUDA bo‘lsa auto, bo‘lmasa CPU
- AMP: amp_context (CUDA->fp16, CPU->bf16)
- Natija: JSON (bboxlar original o'lchamga qaytarilgan)
- Ixtiyoriy: bounding-box chizib PNG saqlash

CLI:
    python -m myproject.detector.infer_rtmdet \
        --ckpt checkpoints/rtmdet_best.pt \
        --img  path/to/image.tif \
        --out  path/to/out.png \
        --conf 0.25 --iou 0.45
"""

import argparse
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from myproject.detector.ml.rtmdet_full import RTMDetFull, decode_outputs, amp_context
from myproject.detector.data_tif_dataset import read_tif_rgb

# --- Trenda ishlatilgan kirish o'lchami (W, H) ---
INPUT_SIZE: Tuple[int, int] = (416, 416)

# --- Faqat rtmdet_best.pt ishlatilishini majburlash ---
ENFORCE_BEST_ONLY = True  # True bo'lsa, ckpt nomi rtmdet_best.pt bo'lishi shart


# ------------------------ yordamchi funksiyalar ------------------------

def _to_tensor(img01: np.ndarray) -> torch.Tensor:
    # [H,W,3] 0..1 -> [1,3,H,W] float32
    t = torch.from_numpy(img01.astype(np.float32)).permute(2, 0, 1).contiguous()
    return t.unsqueeze(0)

def _resize_np(img01: np.ndarray, size: Tuple[int,int]) -> np.ndarray:
    Wt, Ht = size
    try:
        import cv2
        return cv2.resize((img01*255).astype(np.uint8), (Wt, Ht),
                          interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    except Exception:
        return np.array(
            Image.fromarray((img01*255).astype(np.uint8)).resize((Wt, Ht), Image.BILINEAR)
        ) / 255.0

def _scale_boxes_to_original(
    boxes_xyxy: torch.Tensor,
    in_size: Tuple[int,int],
    orig_hw: Tuple[int,int]
) -> np.ndarray:
    """in_size=(W_t,H_t) dan original (H,W) ga qaytarish."""
    H0, W0 = orig_hw
    Wt, Ht = in_size
    sx = W0 / float(Wt)
    sy = H0 / float(Ht)
    b = boxes_xyxy.detach().cpu().numpy().copy()
    b[:, [0, 2]] *= sx
    b[:, [1, 3]] *= sy
    return b


# ----------------------------- detektor klass -----------------------------

class RTMDetBrainTumorDetector:
    """
    Faqat rtmdet_best.pt orqali inference (ENFORCE_BEST_ONLY=True bo'lsa).
    """
    def __init__(
        self,
        ckpt_path: str | Path,
        device: Optional[str] = None,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        max_det: int = 200
    ):
        # qurilma tanlash (auto)
        if device is None:
            self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        else:
            self.device = torch.device(device) if device in ("cpu","cuda") else (
                torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            )

        ckpt_path = Path(ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint topilmadi: {ckpt_path}")
        if ENFORCE_BEST_ONLY and ckpt_path.name != "rtmdet_best.pt":
            raise ValueError("Faqat rtmdet_best.pt dan foydalanishga ruxsat berilgan (ENFORCE_BEST_ONLY=True).")

        # 1) Checkpointni doimo CPUga yuklaymiz (xavfsiz), so‘ng modelni qurilmaga ko'chiramiz
        state_all = torch.load(str(ckpt_path), map_location="cpu")
        state_dict = state_all.get("model", state_all)  # rtmdet_best.pt odatda {"model": ...}

        # 2) Internetga chiqmasin: pretrained_backbone=False
        self.model = RTMDetFull(num_classes=1, pretrained_backbone=False, device="cpu")
        # versiya farqida ham ishlashi uchun strict=False
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(f"[infer] load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}")

        self.model.eval().to(self.device)

        # decode uchun strides
        self.strides = getattr(self.model, "strides", [8, 16, 32])

        # thresholdlar
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.max_det = int(max_det)

        # AMP sozlamasi (CUDA->fp16, CPU->bf16 odatda foydali)
        self.use_amp = True
        self.amp_dtype = torch.float16 if self.device.type == "cuda" else torch.bfloat16

    @torch.no_grad()
    def predict(self, img_path: str | Path) -> Dict:
        """
        Qaytaradi: dict
        {
            "image": path,
            "size": {"width": W0, "height": H0},
            "detections": [
                {"bbox":[x1,y1,x2,y2], "score":float, "label":0}, ...
            ]
        }
        """
        img_path = Path(img_path)
        if not img_path.exists():
            raise FileNotFoundError(f"Rasm topilmadi: {img_path}")

        # 1) TIF/JPG/PNG -> RGB float01
        img01 = read_tif_rgb(img_path, apply_contrast=False)
        H0, W0 = img01.shape[:2]

        # 2) Resize (train o'lchami)
        img_rs = _resize_np(img01, INPUT_SIZE)  # [H,W,3], 0..1
        if img_rs.ndim == 2:
            img_rs = np.stack([img_rs, img_rs, img_rs], axis=-1)
        elif img_rs.shape[2] > 3:
            img_rs = img_rs[..., :3]

        # 3) Tensor (channels_last optim ixtiyoriy)
        x = _to_tensor(img_rs).to(self.device, non_blocking=True)
        try:
            x = x.to(memory_format=torch.channels_last)
        except Exception:
            pass

        # 4) Forward (AMP universal)
        with amp_context(self.use_amp, self.device, self.amp_dtype):
            outs = self.model(x)

        # 5) Decode
        dets_list = decode_outputs(
            outs, strides=self.strides,
            conf_thresh=self.conf_thresh,
            iou_thresh=self.iou_thresh,
            max_det=self.max_det
        )
        dets = dets_list[0]  # [N,6] (x1,y1,x2,y2,score,label) — input-size koordinatalari

        # 6) Hech narsa topilmasa
        if dets.numel() == 0:
            return {
                "image": str(img_path),
                "size": {"width": W0, "height": H0},
                "detections": []
            }

        # 7) BBoxlarni original o'lchamga qaytarish
        boxes_rs = dets[:, :4]                       # torch
        scores = dets[:, 4].detach().cpu().numpy()
        labels = dets[:, 5].detach().cpu().numpy().astype(int)
        boxes_orig = _scale_boxes_to_original(boxes_rs, INPUT_SIZE, (H0, W0))  # numpy [N,4]

        detections = []
        for i in range(boxes_orig.shape[0]):
            x1, y1, x2, y2 = boxes_orig[i]
            detections.append({
                "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                "score": float(scores[i]),
                "label": int(labels[i])  # 0 — bitta sinf
            })

        return {
            "image": str(img_path),
            "size": {"width": W0, "height": H0},
            "detections": detections,
        }

    @staticmethod
    def draw_and_save(
        image_path: str | Path,
        detections: List[Dict],
        out_path: str | Path,
        color: Tuple[int,int,int]=(255,0,0),
        width: int = 3
    ) -> str:
        """BBoxlarni rasmga chizib, saqlaydi."""
        im = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(im)
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
            score = det.get("score", 0.0)
            draw.text((x1 + 2, y1 + 2), f"{score:.2f}", fill=color)
        out_path = str(out_path)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        im.save(out_path)
        return out_path


# ------------------------------- CLI -------------------------------

def main_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="faqat rtmdet_best.pt ga ruxsat (agar ENFORCE_BEST_ONLY=True)")
    ap.add_argument("--img",  required=True, help="TIF/TIFF yoki PNG/JPG fayl yo'li")
    ap.add_argument("--out",  default="",   help="Chizilgan rasm saqlash yo'li (ixtiyoriy)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou",  type=float, default=0.45)
    ap.add_argument("--device", type=str, default=None, choices=[None, "cpu", "cuda"])
    args = ap.parse_args()

    det = RTMDetBrainTumorDetector(
        ckpt_path=args.ckpt,
        device=args.device,
        conf_thresh=args.conf,
        iou_thresh=args.iou
    )
    out = det.predict(args.img)

    # JSON ko'rsatish (qisqartirilgan)
    print({
        "image": out["image"],
        "size": out["size"],
        "num_dets": len(out["detections"]),
        "first3": out["detections"][:3],
    })

    if args.out:
        if len(out["detections"]) == 0:
            print("Eslatma: deteksiya topilmadi, baribir rasm saqlanadi.")
        saved = det.draw_and_save(args.img, out["detections"], args.out)
        print("Chizilgan rasm:", saved)

if __name__ == "__main__":
    main_cli()
