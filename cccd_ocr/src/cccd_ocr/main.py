import cv2
from pathlib import Path

from paddleocr import PaddleOCR

from cccd_ocr.corner.detect_corners import detect_id_corners
from cccd_ocr.transform.perspective import warp_perspective
from cccd_ocr.text_detect.regions import get_text_regions


def main():
    BASE_DIR = Path(__file__).resolve().parents[2]
    image_path = BASE_DIR / "data" / "samples" / "a.jpg"

    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Không đọc được ảnh: {image_path}")

    # ===== BƯỚC 1: Detect 4 góc =====
    corners = detect_id_corners(img, debug=True)
    if corners is None:
        print("❌ Không detect được CCCD")
        return

    print("✅ Detect thành công 4 góc:")
    print(corners)

    # ===== BƯỚC 2: Warp =====
    warped, ok, reason = warp_perspective(img, corners)
    if not ok:
        print(f"❌ Warp failed: {reason}")
        return

    print("✅ Warp thành công")
    cv2.imshow("Warped", warped)

    # ===== BƯỚC 3: OCR anchor + regions =====
    ocr = PaddleOCR(lang="vi", use_textline_orientation=True)
    ocr_result = ocr.ocr(warped)[0]

    regions = get_text_regions(warped, ocr_result)
    if regions is None:
        print("❌ Không tìm được anchor 'Số / No'")
        return

    for name, roi in regions.items():
        cv2.imshow(f"ROI - {name}", roi)

    print("Nhấn Q hoặc ESC để thoát")

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
