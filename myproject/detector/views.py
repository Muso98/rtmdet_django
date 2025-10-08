# myproject/detector/views.py
from __future__ import annotations

from django.shortcuts import render
from django.conf import settings
from django.views.decorators.http import require_http_methods
from pathlib import Path

from .forms import MRIUploadForm
from .ml.rtmdet_full import RTMDetFull, decode_outputs

import torch
import torchvision.transforms as T
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import os, uuid, traceback

# ====================== Qurilma/AMP yordamchilari ======================

def _select_device() -> torch.device:
    # Afzallik: XPU (Intel GPU) -> CUDA -> CPU
    if hasattr(torch, "xpu"):
        try:
            if torch.xpu.is_available():
                return torch.device("xpu")
        except Exception:
            pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def _amp_context(device: torch.device):
    """
    Universal autocast:
      - cuda/xpu: fp16
      - cpu: bf16 (agar mavjud; bo'lmasa disabled)
    """
    from contextlib import nullcontext
    dev = device.type
    try:
        if dev in ("cuda", "xpu"):
            return torch.amp.autocast(dev, dtype=torch.float16, enabled=True)
        elif dev == "cpu":
            return torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True)
        else:
            return nullcontext()
    except Exception:
        return nullcontext()

# ====================== Model va inference parametrlar ======================

DEVICE = _select_device()

# TRENING kirish o'lchami — settings orqali override qilinishi mumkin
# Eslatma: torchvision Resize (H, W) kutadi!
MODEL_INPUT_WH = getattr(settings, "MODEL_INPUT_WH", (416, 416))  # (W, H) sifatida saqlangan deb faraz qilamiz
MODEL_W, MODEL_H = int(MODEL_INPUT_WH[0]), int(MODEL_INPUT_WH[1])

# Faqat rtmdet_best.pt dan foydalanish sharti
ENFORCE_BEST_ONLY = True

# Model (pretrained_backbone=False — chet tarmoq yuklanmasin)
MODEL = RTMDetFull(num_classes=1, pretrained_backbone=False, device=str(DEVICE)).to(DEVICE)
MODEL.eval()

def load_weights(weight_path: str | Path) -> bool:
    """Checkpoint yuklash (faqat rtmdet_best.ptga ruxsat)."""
    try:
        path = Path(weight_path)
        if not path.exists():
            print(f"[weights] Fayl topilmadi: {path.resolve()}")
            return False

        if ENFORCE_BEST_ONLY and path.name != "rtmdet_best.pt":
            print(f"[weights] Ruxsat yo'q: {path.name}. Faqat rtmdet_best.pt yuklanadi.")
            return False

        ckpt = torch.load(path, map_location=DEVICE)

        # {"model": state_dict, ...} yoki bevosita state_dict
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt

        # strict=False — versiya/kichik tafovutlarga chidamli
        missing, unexpected = MODEL.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"[weights] load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}")

        MODEL.eval()
        print(f"[weights] Yuklandi: {path.resolve()}")
        return True
    except Exception as e:
        print("[weights] Yuklashda xatolik:", e)
        traceback.print_exc()
        return False

# Server ishga tushganda avtomatik yuklash
DEFAULT_WEIGHTS = getattr(
    settings,
    "WEIGHTS_PATH",
    Path(settings.BASE_DIR) / "checkpoints" / "rtmdet_best.pt"
)
if not load_weights(DEFAULT_WEIGHTS):
    # Fallback O'CHIRILDI — faqat rtmdet_best.pt ishlatiladi
    print("[weights] Ogohlantirish: rtmdet_best.pt yuklanmadi. Inference ishlamasligi mumkin.")

# Kirish transform — TRENING o‘lchamiga mos
TRANSFORM = T.Compose([
    T.Resize((MODEL_H, MODEL_W)),  # torchvision: (H, W)
    T.ToTensor()                   # [0..1] float32, [3,H,W]
])

# ============================= Views =============================

@require_http_methods(["GET"])
def home(request):
    return render(request, "detector/home.html")

@require_http_methods(["GET", "POST"])
def detect(request):
    result, advice, output_image_url = None, None, None
    form = MRIUploadForm(request.POST or None, request.FILES or None)

    if request.method == "POST" and form.is_valid():
        try:
            # 1) Rasm va original o‘lcham
            up_file = form.cleaned_data["image"]
            img_pil = Image.open(up_file).convert("RGB")
            orig_w, orig_h = img_pil.size

            # 2) Tensor (MODEL_INPUT_WH)
            x = TRANSFORM(img_pil).unsqueeze(0).to(DEVICE, non_blocking=True)
            try:
                x = x.to(memory_format=torch.channels_last)
            except Exception:
                pass

            # 3) Conf/IoU — formdan xavfsiz olish
            conf = float(form.cleaned_data.get("conf", 0.25) or 0.25)
            iou  = float(form.cleaned_data.get("iou", 0.45) or 0.45)

            # 4) Inferensiya
            with torch.no_grad(), _amp_context(DEVICE):
                outs = MODEL(x)
                dets_list = decode_outputs(
                    outs, strides=MODEL.strides,
                    conf_thresh=conf, iou_thresh=iou, max_det=100
                )

            dets = dets_list[0]  # [N,6] = x1,y1,x2,y2,score,label (MODEL_INPUT koordinatalari)

            if dets.numel() == 0:
                result = "Miya o‘smasi aniqlanmadi."
                advice = "Sog‘lom turmush tarzini davom ettiring va muntazam tekshiruvdan o‘ting."
            else:
                # 5) Score bo‘yicha saralash
                scores = dets[:, 4]
                order = torch.argsort(scores, descending=True)
                dets = dets[order]

                # 6) MODEL_INPUT → originalga masshtablash
                sx, sy = orig_w / float(MODEL_W), orig_h / float(MODEL_H)
                boxes_in = dets[:, :4]
                boxes_orig = boxes_in.clone()
                boxes_orig[:, 0] *= sx; boxes_orig[:, 2] *= sx
                boxes_orig[:, 1] *= sy; boxes_orig[:, 3] *= sy
                boxes_orig[:, 0::2] = boxes_orig[:, 0::2].clamp(0, max(0, orig_w - 1))
                boxes_orig[:, 1::2] = boxes_orig[:, 1::2].clamp(0, max(0, orig_h - 1))
                boxes_draw = boxes_orig.round().long()

                # 7) Natija matnlari
                max_score = float(dets[:, 4].max().item())
                total = boxes_draw.shape[0]
                result = f"Topilgan obyektlar: {total}. Maksimal ishonchlilik: {max_score*100:.2f}%"

                if   max_score < 0.30:
                    advice = "Kichik ehtimollik. Muntazam kuzatuv va simptomlar bo‘lsa shifokor bilan maslahat."
                elif max_score < 0.70:
                    advice = "O‘rtacha ehtimollik. Mutaxassis ko‘rigiga murojaat tavsiya etiladi."
                else:
                    advice = "Yuqori ehtimollik. Tezkor tashxis va qo‘shimcha tekshiruv (mas., kontrastli MRI) tavsiya etiladi."

                # 8) ORIGINAL o‘lchamda chizish
                img_draw = img_pil.copy()
                draw = ImageDraw.Draw(img_draw)
                try:
                    font = ImageFont.truetype("arial.ttf", 16)
                except Exception:
                    font = None

                MAX_SHOW = 30
                to_show = min(total, MAX_SHOW)
                for i in range(to_show):
                    x1, y1, x2, y2 = boxes_draw[i].tolist()
                    sc = float(dets[i, 4].item())
                    draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
                    label_txt = f"{sc*100:.1f}%"
                    tx, ty = x1 + 4, max(0, y1 - 18)
                    draw.text((tx, ty), label_txt, fill=(255, 0, 0), font=font)

                # 9) Saqlash
                out_dir = os.path.join(settings.MEDIA_ROOT, "outputs")
                os.makedirs(out_dir, exist_ok=True)
                filename = f"{uuid.uuid4().hex}.png"
                out_path = os.path.join(out_dir, filename)
                img_draw.save(out_path, format="PNG")
                output_image_url = settings.MEDIA_URL.rstrip("/") + "/outputs/" + filename

        except Exception:
            traceback.print_exc()
            result = "Xatolik yuz berdi. Rasm formatini tekshiring yoki keyinroq urinib ko‘ring."
            advice = "Agar muammo davom etsa, administratorga murojaat qiling."

    return render(request, "detector/detect.html", {
        "form": form,
        "result": result,
        "advice": advice,
        "output_image_url": output_image_url
    })
