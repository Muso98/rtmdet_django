# check_masks.py
from pathlib import Path

images_dir = Path("myproject/data/images")
masks_dir  = Path("myproject/data/masks")

def find_mask_for_image(img_path: Path) -> Path | None:
    stem = img_path.stem  # masalan: "1000_image" yoki "image"
    cand_names = []

    # 1) *_image -> *_mask
    if "_image" in stem:
        cand_names.append(stem.replace("_image", "_mask") + ".tif")

    # 2) aynan shu nom (ba'zan mask ham xuddi shu nomda beriladi)
    cand_names.append(stem + ".tif")

    # 3) *_mask
    cand_names.append(stem + "_mask.tif")

    # 4) oddiy holat: image.tif -> mask.tif
    if stem.lower() == "image":
        cand_names.append("mask.tif")

    # 5) ehtimoliy boshqa suffixlar
    cand_names.append(stem + "_seg.tif")
    cand_names.append(stem + "_gt.tif")

    # Ketma-ket qidiramiz
    for name in cand_names:
        p = masks_dir / name
        if p.exists():
            return p
    return None

images = sorted(images_dir.glob("*.tif"))

print("=== TEKSHIRUV (image -> mask mapping) ===")
found = 0
missing = 0

for img_path in images:
    m = find_mask_for_image(img_path)
    if m:
        print(f"[OK] {img_path.name}  ↔  {m.name}")
        found += 1
    else:
        print(f"[!] Mask topilmadi: {img_path.name}")
        missing += 1

print(f"\nJami rasmlar: {len(images)} | Juft topildi: {found} | Topilmadi: {missing}")
