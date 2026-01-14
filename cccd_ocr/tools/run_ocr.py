import re
import json
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ultralytics import YOLO

# Optional: Tesseract for digits/date
USE_TESSERACT_DEFAULT = True
try:
    import pytesseract
except Exception:
    pytesseract = None


CLASSES = ["id_number", "full_name", "date_of_birth", "gender", "nationality"]
YEAR_MAX_DEFAULT = 2026  # adjust if needed


# --------------------------- VietOCR ---------------------------
from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg


def init_vietocr(device="cuda:0", arch="vgg_transformer"):
    # arch: "vgg_seq2seq" (faster) or "vgg_transformer" (more accurate)
    config = Cfg.load_config_from_name(arch)
    config["device"] = device
    config["cnn"]["pretrained"] = False
    return Predictor(config)


def ocr_vietocr(predictor, crop_bgr):
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    s = predictor.predict(pil)
    return (s or "").strip()


# --------------------------- Utils ---------------------------
def order_best_per_class(res):
    """Pick best box per class_id by confidence."""
    best = {}
    if res.boxes is None:
        return best

    boxes = res.boxes
    cls = boxes.cls.detach().cpu().numpy().astype(int)
    conf = boxes.conf.detach().cpu().numpy()
    xyxy = boxes.xyxy.detach().cpu().numpy()

    for c, p, b in zip(cls, conf, xyxy):
        if (c not in best) or (p > best[c][0]):
            best[c] = (float(p), b)
    return best


def crop_with_pad(img, xyxy, pad_ratio=0.06, border=12):
    """Crop + add padding and white border to stabilize OCR."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = xyxy
    bw = x2 - x1
    bh = y2 - y1
    pad = pad_ratio * max(bw, bh)

    x1 = int(max(0, x1 - pad))
    y1 = int(max(0, y1 - pad))
    x2 = int(min(w - 1, x2 + pad))
    y2 = int(min(h - 1, y2 + pad))

    crop = img[y1:y2, x1:x2].copy()

    # add white border helps OCR
    crop = cv2.copyMakeBorder(
        crop, border, border, border, border,
        cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    return crop


def preprocess_for_tesseract(crop_bgr, scale=4):
    """High-contrast preprocess for digits/date."""
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(g)

    g = cv2.GaussianBlur(g, (3, 3), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def ocr_tesseract_best(crop_bgr, whitelist, lang="eng"):
    """Try multiple psm modes and pick the longest (usually keeps more digits)."""
    if pytesseract is None:
        return ""

    img = preprocess_for_tesseract(crop_bgr, scale=4)
    candidates = []
    for psm in (7, 6, 8):
        config = f'--oem 3 --psm {psm} --dpi 300 -c tessedit_char_whitelist={whitelist}'
        s = pytesseract.image_to_string(img, lang=lang, config=config)
        s = re.sub(r"\s+", "", s)
        candidates.append(s)

    candidates.sort(key=len, reverse=True)
    return candidates[0] if candidates else ""


# --------------------------- Normalization ---------------------------
def normalize_gender(t: str) -> str:
    s = (t or "").strip().lower()
    s = re.sub(r"\s+", " ", s)

    # keep letters only (rough)
    s2 = re.sub(r"[^a-zàáạảãâầấậẩẫăằắặẳẵđèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹ ]", "", s)

    # Map common errors
    if "nam" in s2 or s2 in ("man", "na", "am"):
        return "Nam"
    if "nữ" in s2 or "nu" in s2:
        return "Nữ"

    # very short garbage -> empty
    if len(s2.replace(" ", "")) <= 1:
        return ""
    return t.strip()


def normalize_nationality(t: str) -> str:
    s = (t or "").strip().lower()
    s_ascii = re.sub(r"[^a-z ]", "", s)

    # CCCD nationality usually "Việt Nam"
    if "viet" in s_ascii:
        return "Việt Nam"
    if "nam" in s_ascii and len(s_ascii) <= 12:
        return "Việt Nam"

    # common OCR mistakes -> still Việt Nam
    if any(x in s_ascii for x in ["vien nam", "viet niem", "viet nam"]):
        return "Việt Nam"

    return t.strip()


def dob_valid(dd, mm, yyyy, year_max=YEAR_MAX_DEFAULT):
    try:
        d = int(dd)
        m = int(mm)
        y = int(yyyy)
    except Exception:
        return False

    if not (1 <= d <= 31 and 1 <= m <= 12):
        return False
    if not (1900 <= y <= year_max):
        return False
    return True


def normalize_dob(raw: str, year_max=YEAR_MAX_DEFAULT) -> str:
    s = (raw or "").strip()
    s = re.sub(r"[^0-9/]", "", s)

    # Case: already has '/'
    if "/" in s:
        parts = [p for p in s.split("/") if p]
        if len(parts) >= 3:
            dd = re.sub(r"\D", "", parts[0])[:2]
            mm = re.sub(r"\D", "", parts[1])[:2]
            yyyy = re.sub(r"\D", "", parts[2])[:4]

            if len(dd) == 2 and len(mm) == 2 and len(yyyy) == 4:
                if dob_valid(dd, mm, yyyy, year_max):
                    return f"{dd}/{mm}/{yyyy}"
                # try swap dd/mm if OCR swapped
                if dob_valid(mm, dd, yyyy, year_max):
                    return f"{mm}/{dd}/{yyyy}"

    # Case: no '/', find ddmmyyyy inside digits by sliding window
    digits = re.sub(r"\D", "", s)
    if len(digits) >= 8:
        for i in range(0, len(digits) - 7):
            cand = digits[i:i+8]
            dd, mm, yyyy = cand[:2], cand[2:4], cand[4:]
            if dob_valid(dd, mm, yyyy, year_max):
                return f"{dd}/{mm}/{yyyy}"
            if dob_valid(mm, dd, yyyy, year_max):
                return f"{mm}/{dd}/{yyyy}"

    return ""


def normalize_id(raw: str) -> str:
    digits = re.sub(r"\D", "", (raw or ""))
    # CCCD often 12 digits; keep best 12-digit window if too long
    if len(digits) == 12:
        return digits
    if len(digits) > 12:
        # choose window with most stable look (just take last 12 if prefix noise)
        return digits[-12:]
    return digits  # keep whatever for debugging


def postprocess(field, text, year_max=YEAR_MAX_DEFAULT):
    t = (text or "").strip()
    t = re.sub(r"\s+", " ", t)

    if field == "id_number":
        return normalize_id(t)

    if field == "date_of_birth":
        return normalize_dob(t, year_max=year_max)

    if field == "gender":
        return normalize_gender(t)

    if field == "nationality":
        return normalize_nationality(t)

    if field == "full_name":
        return t

    return t


# --------------------------- Main pipeline ---------------------------
def run(args):
    root = Path(__file__).resolve().parents[1]

    img_dir = (root / args.source).resolve() if not Path(args.source).is_absolute() else Path(args.source)
    out_dir = (root / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    crop_dir = out_dir / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    model_path = (root / args.model).resolve() if not Path(args.model).is_absolute() else Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")

    if not img_dir.exists():
        raise SystemExit(f"Image dir not found: {img_dir}")

    use_tess = args.use_tesseract and (pytesseract is not None)

    model = YOLO(str(model_path))
    predictor = init_vietocr(device=args.vietocr_device, arch=args.vietocr_arch)

    img_paths = sorted(list(img_dir.glob("*.jpg"))) + sorted(list(img_dir.glob("*.png")))
    if not img_paths:
        raise SystemExit(f"No images found in {img_dir}")

    results = []

    for img_path in img_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        res = model(img, conf=args.conf, iou=args.iou, verbose=False)[0]
        best = order_best_per_class(res)

        per_img = {"image": img_path.name, "fields": {}}

        subdir = crop_dir / img_path.stem
        subdir.mkdir(parents=True, exist_ok=True)

        for cid, cname in enumerate(CLASSES):
            if cid not in best:
                per_img["fields"][cname] = {"text": "", "conf": 0.0, "status": "MISSING"}
                continue

            conf, xyxy = best[cid]
            crop = crop_with_pad(img, xyxy, pad_ratio=args.pad_ratio, border=args.border)
            cv2.imwrite(str(subdir / f"{cname}.jpg"), crop)

            text_candidates = []

            # Field-specific OCR
            if use_tess and cname == "id_number":
                t = ocr_tesseract_best(crop, whitelist="0123456789", lang="eng")
                if t:
                    text_candidates.append(t)

            if use_tess and cname == "date_of_birth":
                t = ocr_tesseract_best(crop, whitelist="0123456789/", lang="eng")
                if t:
                    text_candidates.append(t)

            # Always add VietOCR candidate (best for Vietnamese text)
            text_candidates.append(ocr_vietocr(predictor, crop))

            # choose best by postprocess validity
            best_text = ""
            best_score = -1

            for cand in text_candidates:
                pp = postprocess(cname, cand, year_max=args.year_max)

                score = 0
                if cname == "date_of_birth":
                    score = 2 if pp else 0  # valid DOB only if normalized non-empty
                elif cname == "id_number":
                    # prefer 12 digits
                    score = 2 if len(pp) == 12 else (1 if len(pp) >= 9 else 0)
                elif cname == "gender":
                    score = 2 if pp in ("Nam", "Nữ") else (1 if pp else 0)
                elif cname == "nationality":
                    score = 2 if pp == "Việt Nam" else (1 if pp else 0)
                else:
                    # full_name: prefer longer non-empty
                    score = min(2, len(pp) // 5) if pp else 0

                if score > best_score:
                    best_score = score
                    best_text = pp

            per_img["fields"][cname] = {
                "text": best_text,
                "conf": conf,
                "status": "OK" if best_text else "EMPTY"
            }

        results.append(per_img)

        if args.print:
            print(f"\n[{img_path.name}]")
            for k in CLASSES:
                print(f"  {k:>12}: {per_img['fields'][k]['text']}")

    out_json = out_dir / "results.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n✅ Saved: {out_json}")
    print(f"✅ Crops: {crop_dir}")
    print(f"✅ use_tesseract: {use_tess} | vietocr_arch: {args.vietocr_arch}")


def parse_args():
    p = argparse.ArgumentParser(description="CCCD OCR: YOLO crop -> OCR -> JSON")

    p.add_argument("--source", default="data/warped", help="Input folder (default: data/warped)")
    p.add_argument("--out", default="data/ocr_results", help="Output folder (default: data/ocr_results)")
    p.add_argument("--model", default="runs/detect/train/weights/best.pt", help="YOLO best.pt path")

    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)

    p.add_argument("--pad-ratio", dest="pad_ratio", type=float, default=0.06)
    p.add_argument("--border", type=int, default=12)

    p.add_argument("--use-tesseract", action="store_true", default=USE_TESSERACT_DEFAULT,
                   help="Use Tesseract for id_number/date_of_birth (recommended)")
    p.add_argument("--no-tesseract", dest="use_tesseract", action="store_false",
                   help="Disable Tesseract, VietOCR only")

    p.add_argument("--vietocr-arch", default="vgg_transformer",
                   choices=["vgg_transformer", "vgg_seq2seq"])
    p.add_argument("--vietocr-device", default="cuda:0", help="cuda:0 or cpu")

    p.add_argument("--year-max", type=int, default=YEAR_MAX_DEFAULT)
    p.add_argument("--print", action="store_true", help="Print recognized texts to console (PII risk)")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
