from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tifffile
from PIL import Image
from ultralytics import YOLO


def pick_weights(model_root: Path) -> Path:
    weights = sorted(model_root.rglob("*.pt"))
    if not weights:
        raise FileNotFoundError(f"No .pt weights found under {model_root}")
    for w in weights:
        if w.name == "best.pt":
            return w
    return weights[0]


def find_images(images_root: Path) -> List[Path]:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
    exts = exts + tuple(e.upper() for e in exts)
    return sorted([p for p in images_root.rglob("*") if p.is_file() and p.suffix in exts])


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


def save_binary_mask(mask01: np.ndarray, out_path: Path) -> None:
    Image.fromarray((mask01.astype(np.uint8) * 255)).save(out_path)


def xyxy_to_xywh(xyxy: List[float]) -> List[float]:
    x1, y1, x2, y2 = xyxy
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def export_image_predictions(
    model: YOLO,
    image_path: Path,
    out_root: Path,
    dataset_name: str,
    split_name: str,
) -> Tuple[int, bool]:
    img = load_tif_as_uint8_rgb(image_path)
    results = model.predict(source=img, verbose=False)
    r = results[0]

    img_out = out_root / f"yolo_{dataset_name}_{split_name}" / image_path.stem
    img_out.mkdir(parents=True, exist_ok=True)

    instances: List[Dict[str, Any]] = []
    has_masks = r.masks is not None and getattr(r.masks, "data", None) is not None

    boxes = r.boxes

    if has_masks:
        masks = r.masks.data.cpu().numpy()

        for i in range(masks.shape[0]):
            mask_name = f"mask_{i:03d}.png"
            save_binary_mask(masks[i] > 0.5, img_out / mask_name)

            cls_id: Optional[int] = None
            score: Optional[float] = None
            bbox_xyxy: Optional[List[float]] = None
            bbox_xywh: Optional[List[float]] = None

            if boxes is not None and i < len(boxes):
                cls_id = int(boxes.cls[i].item())
                score = float(boxes.conf[i].item())
                bbox_xyxy = [float(x) for x in boxes.xyxy[i].tolist()]
                bbox_xywh = xyxy_to_xywh(bbox_xyxy)

            instances.append(
                {
                    "id": i,
                    "mask_name": mask_name,
                    "class_id": cls_id,
                    "score": score,
                    "bbox_xyxy": bbox_xyxy,
                    "bbox_xywh": bbox_xywh,
                }
            )
    else:
        if boxes is not None:
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                score = float(boxes.conf[i].item())
                bbox_xyxy = [float(x) for x in boxes.xyxy[i].tolist()]
                instances.append(
                    {
                        "id": i,
                        "mask_name": None,
                        "class_id": cls_id,
                        "score": score,
                        "bbox_xyxy": bbox_xyxy,
                        "bbox_xywh": xyxy_to_xywh(bbox_xyxy),
                    }
                )

    info = {
        "image": str(image_path),
        "dataset": dataset_name,
        "split": split_name,
        "num_instances": len(instances),
        "instances": instances,
    }
    (img_out / "masks.json").write_text(json.dumps(info, indent=2))

    return len(instances), has_masks


def export_split(
    split: str = "validation",
    conf: float = 0.25,
    max_images: Optional[int] = None,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    dataset_root = project_root / "data"
    model_root = project_root / "model"
    out_root = project_root / "outputs"

    weights_path = pick_weights(model_root)
    model = YOLO(str(weights_path))

    for dataset_name in ["beets", "maize"]:
        split_dir = dataset_root / dataset_name / "images" / split
        base_dir = dataset_root / dataset_name / "images"

        image_paths = find_images(split_dir)
        used_dir = split_dir

        if not image_paths:
            image_paths = find_images(base_dir)
            used_dir = base_dir

        if not image_paths:
            raise FileNotFoundError(
                f"No images found for dataset='{dataset_name}'. Tried: {split_dir} and {base_dir}"
            )

        if max_images is not None:
            image_paths = image_paths[:max_images]

        print(f"Using weights: {weights_path}")
        print(f"Dataset: {dataset_name} | split: {split} | images: {len(image_paths)} | images_dir: {used_dir} | conf: {conf}")

        for img_path in image_paths:
            n, has_masks = export_image_predictions(model, img_path, out_root, dataset_name, split)
            print(f"{dataset_name}/{split} {img_path.name}: {n} instances | masks={has_masks}")


def main() -> None:
    export_split(split="validation", conf=0.25, max_images=None)


if __name__ == "__main__":
    main()
