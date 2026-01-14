# perspective.py
# Warp perspective + auto-fix upside-down (180°) cases after warp
#
# Compatible with your current code:
#   warped, ok, reason = warp_perspective(img, corners)
#
import cv2
import numpy as np
from typing import Optional, Tuple


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order points as: TL, TR, BR, BL
    """
    pts = np.asarray(pts, dtype=np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # TL
    rect[2] = pts[np.argmax(s)]   # BR

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # TR
    rect[3] = pts[np.argmax(diff)]  # BL

    return rect


def _rotate_180(img: np.ndarray) -> np.ndarray:
    return cv2.rotate(img, cv2.ROTATE_180)


def _text_ink_ratio(gray: np.ndarray, band: float = 0.20) -> Tuple[float, float]:
    """
    Fallback heuristic: measure 'ink density' on top band vs bottom band.
    Returns (top_ink, bottom_ink) in [0..1]
    """
    h, w = gray.shape[:2]
    bh = max(12, int(h * band))

    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, k, iterations=1)

    top = thr[:bh, :]
    bot = thr[h - bh:, :]

    top_ink = float(np.mean(top > 0))
    bot_ink = float(np.mean(bot > 0))
    return top_ink, bot_ink


def fix_upright_180(
    warped: np.ndarray,
    debug: bool = False,
    enable_face: bool = True,
    # CCCD mặt trước thường ảnh chân dung ở bên trái
    face_expected_side: str = "left",
    ink_band: float = 0.20,
    ink_flip_ratio: float = 1.20,
) -> Tuple[np.ndarray, str]:
    """
    Auto-fix 180° rotation after warp.
    Priority:
      1) Face side heuristic (if enable_face=True)
      2) Ink density top vs bottom fallback

    Returns: (warped_fixed, why)
    """
    if warped is None or warped.size == 0:
        return warped, "EMPTY"

    h, w = warped.shape[:2]
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    # 1) Face heuristic (best for CCCD front)
    if enable_face:
        try:
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
            )
            if len(faces) > 0:
                # take largest face
                x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
                cx = x + fw / 2.0

                if face_expected_side == "left":
                    need_flip = (cx > w / 2.0)
                else:
                    need_flip = (cx < w / 2.0)

                if debug:
                    print(f"[FACE] faces={len(faces)} cx={cx:.1f}/{w} need_flip={need_flip}")

                if need_flip:
                    return _rotate_180(warped), "FLIP_BY_FACE"
                return warped, "OK_BY_FACE"
        except Exception as e:
            if debug:
                print("[FACE] error:", e)

    # 2) Ink density fallback
    top_ink, bot_ink = _text_ink_ratio(gray, band=ink_band)
    if debug:
        print(f"[INK] top={top_ink:.4f} bot={bot_ink:.4f}")

    if bot_ink > top_ink * ink_flip_ratio:
        return _rotate_180(warped), "FLIP_BY_INK"

    return warped, "OK_BY_INK"


def warp_perspective(
    image: np.ndarray,
    corners: Optional[np.ndarray],
    min_width: int = 300,
    min_height: int = 200,
    aspect_ratio_range: Tuple[float, float] = (1.3, 1.8),
    # NEW (but backward compatible): auto upright 180° after warp
    auto_upright_180: bool = True,
    enable_face_upright: bool = True,
    debug: bool = False,
):
    """
    Warp CCCD và kiểm tra warp có hợp lệ hay không

    Returns:
        warped_img (np.ndarray or None)
        ok (bool)
        reason (str)
    """
    # 1) Validate corners
    if corners is None or len(corners) != 4:
        return None, False, "INVALID_CORNERS"

    rect = order_points(corners)
    (tl, tr, br, bl) = rect

    # 2) Compute size
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))

    # 3) Size check
    if maxWidth < min_width or maxHeight < min_height:
        return None, False, "WARP_TOO_SMALL"

    # 4) Aspect ratio check (CCCD ~ 1.5–1.6)
    ratio = (maxWidth / maxHeight) if maxHeight > 0 else 0.0
    if not (aspect_ratio_range[0] <= ratio <= aspect_ratio_range[1]):
        return None, False, f"BAD_ASPECT_RATIO ({ratio:.2f})"

    # 5) Warp
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    # 6) Final sanity check
    if warped is None or warped.size == 0:
        return None, False, "WARP_FAILED"

    # 7) Auto-fix upside-down 180° (NEW)
    if auto_upright_180:
        warped2, why = fix_upright_180(
            warped,
            debug=debug,
            enable_face=enable_face_upright,
            face_expected_side="left",
            ink_band=0.20,
            ink_flip_ratio=1.20,
        )
        warped = warped2
        # keep compatibility but expose what happened
        return warped, True, f"OK ({why})"

    return warped, True, "OK"
