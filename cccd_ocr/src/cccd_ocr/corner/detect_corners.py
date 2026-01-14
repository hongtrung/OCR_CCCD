# detect_corners.py
# Robust ID card corner detection (CCCD) with fallback
#
# Compatible with your current code:
#   corners = detect_id_corners(img, debug=False)
#
# Returns:
#   corners: np.ndarray (4,2) float32 or None

import cv2
import numpy as np
from typing import Optional, Tuple


def _debug_draw(img: np.ndarray, points: np.ndarray, win: str = "Detected ID Card"):
    dbg = img.copy()
    pts = np.asarray(points, dtype=np.int32)
    cv2.drawContours(dbg, [pts], -1, (0, 255, 0), 3)
    for i, p in enumerate(pts):
        cv2.circle(dbg, tuple(p), 8, (0, 0, 255), -1)
        cv2.putText(
            dbg, str(i),
            tuple(p),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (255, 0, 0), 2
        )
    cv2.imshow(win, dbg)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def detect_id_corners(
    image: np.ndarray,
    debug: bool = False,
    # Optional tuning knobs (safe defaults)
    min_area_ratio: float = 0.10,
    max_candidates: int = 8,
    adaptive_block_size: int = 31,
    adaptive_C: int = 10,
    morph_kernel: Tuple[int, int] = (5, 5),
    morph_iters: int = 2,
) -> Optional[np.ndarray]:
    """
    Robust ID card corner detection with fallback.

    Strategy:
      1) Adaptive threshold + close morphology to connect edges
      2) Find external contours, take top big ones
      3) Prefer approxPolyDP -> 4 corners
      4) Fallback to minAreaRect box

    Returns:
      corners (4,2) float32 or None
    """
    if image is None or image.size == 0:
        return None

    H, W = image.shape[:2]
    img_area = float(H * W)

    orig = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 1) Blur to reduce noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2) Adaptive threshold
    # NOTE: block_size must be odd and >= 3
    if adaptive_block_size % 2 == 0:
        adaptive_block_size += 1
    adaptive_block_size = max(3, adaptive_block_size)

    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        adaptive_block_size,
        adaptive_C
    )

    # 3) Morphology close to connect edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, morph_kernel)
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=morph_iters)

    # 4) Contours
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # sort by area desc
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:max_candidates]

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_ratio * img_area:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        # Case 1: got 4 corners
        if len(approx) == 4 and cv2.isContourConvex(approx):
            corners = approx.reshape(4, 2).astype(np.float32)
            if debug:
                _debug_draw(orig, corners)
            return corners

        # Case 2: fallback minAreaRect
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect).astype(np.float32)
        if debug:
            _debug_draw(orig, box)
        return box

    return None
