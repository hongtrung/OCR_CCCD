from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

NUM_CLASSES = 5
REQUIRE_5_BOXES = True  # mỗi ảnh phải có đúng 5 bbox (0..4)

def main():
    root = Path(__file__).resolve().parents[1]  # .../cccd_ocr
    images_dir = root / "data" / "warped"
    labels_dir = root / "data" / "warped_labels"

    if not images_dir.exists():
        raise SystemExit(f"Not found: {images_dir}")
    if not labels_dir.exists():
        raise SystemExit(f"Not found: {labels_dir}")

    imgs = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    if not imgs:
        raise SystemExit("No images found")

    missing = 0
    bad = 0
    bad_files = 0

    for im in imgs:
        lab = labels_dir / f"{im.stem}.txt"
        if not lab.exists():
            print("[MISSING]", lab.name)
            missing += 1
            continue

        lines = [x.strip() for x in lab.read_text(encoding="utf-8").splitlines() if x.strip()]

        if REQUIRE_5_BOXES and len(lines) != 5:
            print(f"[BAD] {lab.name}: expected 5 boxes, got {len(lines)}")
            bad_files += 1

        for li, line in enumerate(lines, 1):
            parts = line.split()
            if len(parts) != 5:
                print(f"[BAD] {lab.name}:{li} wrong columns: {line}")
                bad += 1
                continue

            try:
                c = int(parts[0])
                vals = list(map(float, parts[1:]))
            except Exception:
                print(f"[BAD] {lab.name}:{li} parse error: {line}")
                bad += 1
                continue

            if not (0 <= c < NUM_CLASSES):
                print(f"[BAD] {lab.name}:{li} class out of range: {c}")
                bad += 1

            if any(v < 0 or v > 1 for v in vals):
                print(f"[BAD] {lab.name}:{li} coord out of [0..1]: {line}")
                bad += 1

    print("\n===== SUMMARY =====")
    print("Images:", len(imgs))
    print("Missing labels:", missing)
    print("Bad lines:", bad)
    print("Bad files (not 5 boxes):", bad_files)
    print("Images dir:", images_dir)
    print("Labels dir:", labels_dir)

if __name__ == "__main__":
    main()

