# detector/forms.py
from django import forms
from django.core.exceptions import ValidationError

class MRIUploadForm(forms.Form):
    """
    MRI yoki boshqa tibbiy tasvirlarni yuklash formasi.
    Quyidagi formatlar ruxsat etiladi:
      - PNG, JPG, JPEG
      - TIFF, TIF
      - PDF (skanerlangan hujjatlar uchun)
      - GIF (animatsion tasvirlar uchun)
    """
    image = forms.FileField(
        label="MRI tasvirni tanlang (PNG, JPG, TIFF, PDF, GIF)",
        widget=forms.ClearableFileInput(attrs={"accept": ".png,.jpg,.jpeg,.tif,.tiff,.pdf,.gif"})
    )

    conf = forms.FloatField(
        initial=0.25,
        min_value=0.01,
        max_value=0.99,
        label="Ishonchlilik (Confidence Threshold)"
    )

    iou = forms.FloatField(
        initial=0.45,
        min_value=0.05,
        max_value=0.95,
        label="IoU threshold"
    )

    def clean_image(self):
        """Fayl hajmi, format va xavfsizligi tekshiriladi."""
        img = self.cleaned_data["image"]

        # 1️⃣ Hajm cheklovi: 15 MB dan oshmasin
        max_size_mb = 15
        if img.size > max_size_mb * 1024 * 1024:
            raise ValidationError(f"Fayl hajmi {max_size_mb} MB dan kichik bo‘lishi kerak.")

        # 2️⃣ MIME turini tekshirish (xavfsizlik uchun)
        allowed_types = (
            "image/png",
            "image/jpeg",
            "image/jpg",
            "image/tiff",
            "image/tif",
            "image/gif",
            "application/pdf",
        )
        content_type = getattr(img, "content_type", "").lower()
        if content_type not in allowed_types:
            raise ValidationError("Faqat PNG, JPG, TIFF, PDF yoki GIF fayllar ruxsat etiladi.")

        # 3️⃣ Fayl nomini xavfsiz shaklga keltirish (ixtiyoriy, lekin xavfsizlik uchun foydali)
        ext = img.name.split(".")[-1].lower()
        if ext not in ["png", "jpg", "jpeg", "tif", "tiff", "pdf", "gif"]:
            raise ValidationError("Fayl kengaytmasi noto‘g‘ri. Ruxsat etilgan: png, jpg, tiff, pdf, gif.")

        return img
