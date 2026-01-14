import random, shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

CLASSES = [
    "id_number",
    "full_name",
    "date_of_birth",
    "gender",
    "nationality",
]

def main():
    root = Path(__file__).resolve().parents[1]  # cccd_ocr
    images_dir = root / "data" / "warped"
    labels_dir = root / "data" / "warped_labels"
    out_dir = root / "data" / "yolo_dataset"

    val_ratio = 0.2
    seed = 42

    imgs = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    pairs = [(im, labels_dir / f"{im.stem}.txt") for im in imgs]

    random.seed(seed)
    random.shuffle(pairs)

    n_val = int(len(pairs) * val_ratio)
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    for split in ["train", "val"]:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    def copy_pairs(pairs, split):
        for im, lab in pairs:
            shutil.copy2(im, out_dir / "images" / split / im.name)
            shutil.copy2(lab, out_dir / "labels" / split / lab.name)

    copy_pairs(train_pairs, "train")
    copy_pairs(val_pairs, "val")

    names_yaml = "\n".join([f"  {i}: {n}" for i, n in enumerate(CLASSES)])
    (out_dir / "data.yaml").write_text(
        f"path: {out_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n\n"
        f"names:\n{names_yaml}\n",
        encoding="utf-8"
    )

    print("✅ Dataset ready")
    print("Train:", len(train_pairs))
    print("Val:", len(val_pairs))
    print("data.yaml:", out_dir / "data.yaml")

if __name__ == "__main__":
    main()
