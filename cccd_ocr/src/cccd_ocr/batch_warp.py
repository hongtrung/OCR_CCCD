# batch_warp.py
import cv2
import numpy as np
from pathlib import Path

from cccd_ocr.corner.detect_corners import detect_id_corners
from cccd_ocr.transform.perspective import warp_perspective


def _imread_with_exif(path: Path):
    """
    Try to honor phone EXIF orientation (many mobile photos rely on EXIF rotate tags).
    Falls back to cv2.imread if Pillow is not available.
    """
    try:
        from PIL import Image, ImageOps  # type: ignore
        img = Image.open(str(path))
        img = ImageOps.exif_transpose(img)
        arr = np.array(img)

        # Convert to BGR for OpenCV
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception:
        return cv2.imread(str(path))


def process_one_image(img_path: Path, out_dir: Path, debug: bool = False) -> bool:
    img = _imread_with_exif(img_path)
    if img is None:
        print(f"❌ Không đọc được ảnh: {img_path.name}")
        return False

    corners = detect_id_corners(img, debug=False)
    if corners is None:
        print(f"❌ Không detect được CCCD: {img_path.name}")
        return False

    warped, ok, reason = warp_perspective(
        img,
        corners,
        auto_upright_180=True,      # ✅ fix ảnh bị ngược 180°
        enable_face_upright=True,   # ưu tiên face nếu là mặt trước
        debug=debug
    )
    if not ok:
        print(f"❌ Warp fail ({reason}): {img_path.name}")
        return False

    out_path = out_dir / img_path.name
    cv2.imwrite(str(out_path), warped)
    print(f"✅ OK: {img_path.name}  -> {reason}")
    return True


def main():
    BASE_DIR = Path(__file__).resolve().parents[2]

    input_dir = BASE_DIR / "data" / "raw"
    output_dir = BASE_DIR / "data" / "warped"
    output_dir.mkdir(parents=True, exist_ok=True)

    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        images.extend(input_dir.glob(ext))

    print(f"🔍 Tìm thấy {len(images)} ảnh trong: {input_dir}")

    success = 0
    for i, img_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {img_path.name}")
        if process_one_image(img_path, output_dir, debug=False):
            success += 1

    print(f"\n🎯 Hoàn thành: {success}/{len(images)} ảnh warp thành công")
    print(f"📁 Output: {output_dir}")


if __name__ == "__main__":
    main()
