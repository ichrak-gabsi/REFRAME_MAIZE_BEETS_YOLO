from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import tifffile
from ultralytics import YOLO


def pick_weights(model_root: Path) -> Path:
    weights = sorted(model_root.rglob("*.pt"))
    if not weights:
        raise FileNotFoundError(f"No .pt weights found under {model_root}")
    for w in weights:
        if w.name == "best.pt":
            return w
    return weights[0]


def find_first_image(images_root: Path) -> Path:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
    exts = exts + tuple(e.upper() for e in exts)
    for p in images_root.rglob("*"):
        if p.is_file() and p.suffix in exts:
            return p
    raise FileNotFoundError(f"No images found under {images_root}")


def load_tif_as_uint8_rgb(tif_path: Path) -> np.ndarray:
    img = tifffile.imread(str(tif_path))

    if img.ndim > 3:
        img = img[0]

    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)

    if img.ndim == 3 and img.shape[-1] == 4:
        img = img[..., :3]

    if img.dtype != np.uint8:
        img_f = img.astype(np.float32)
        img_f = (img_f - img_f.min()) / (img_f.max() - img_f.min() + 1e-8) * 255.0
        img = img_f.astype(np.uint8)

    return img


def safe_len(x: Optional[object]) -> int:
    try:
        return 0 if x is None else len(x)  # type: ignore[arg-type]
    except Exception:
        return 0


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    model_root = project_root / "model"
    data_root = project_root / "data"

    weights_path = pick_weights(model_root)

    candidates = [
        data_root / "beets" / "images",
        data_root / "maize" / "images",
        data_root / "images",
        data_root,
    ]
    images_root = next((p for p in candidates if p.exists()), None)
    if images_root is None:
        raise FileNotFoundError(
            f"Could not find images under {data_root}. Tried: " + ", ".join(str(p) for p in candidates)
        )

    image_path = find_first_image(images_root)

    print("WEIGHTS:", weights_path)
    print("IMAGE:", image_path)

    model = YOLO(str(weights_path))
    img = load_tif_as_uint8_rgb(image_path) if image_path.suffix.lower() in (".tif", ".tiff") else str(image_path)

    results = model.predict(source=img, verbose=False)
    r = results[0]

    n_boxes = safe_len(r.boxes)
    has_masks = r.masks is not None and getattr(r.masks, "data", None) is not None and safe_len(r.masks.data) > 0

    cls_preview = None
    conf_preview = None
    if r.boxes is not None and getattr(r.boxes, "cls", None) is not None and safe_len(r.boxes.cls) > 0:
        cls_preview = r.boxes.cls[:5].cpu().numpy().tolist()
    if r.boxes is not None and getattr(r.boxes, "conf", None) is not None and safe_len(r.boxes.conf) > 0:
        conf_preview = r.boxes.conf[:5].cpu().numpy().tolist()

    print("Detections:", n_boxes)
    print("Masks available:", has_masks)
    print("Classes (first 5):", cls_preview)
    print("Scores  (first 5):", conf_preview)


if __name__ == "__main__":
    main()
