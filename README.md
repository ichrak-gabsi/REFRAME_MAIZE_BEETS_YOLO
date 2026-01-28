# REFRAME – YOLO Inference (UOS Maize / Beets dataset)

This repository contains scripts and documentation to run a provided Ultralytics
YOLO model on the UOS maize and beets datasets and export predictions in a
reproducible way.

⚠️ Dataset files, model weights, and outputs are **NOT included** due to confidentiality.

---

## Structure

- `scripts/test_yolo_inference.py`  
  Sanity check: loads the YOLO model and runs inference on one image.

- `scripts/run_yolo_on_dataset.py`  
  Runs YOLO inference on the maize and beets datasets and exports predictions to:
  `outputs/yolo_<dataset>_<split>/<image_name>/masks.json`  
  along with binary mask images (if available).

- `docs/ENVIRONMENT.md`  
  Environment setup instructions and software versions.

- `docs/DATASET_SUMMARY.md`  
  Overview of the UOS maize / beets datasets, including structure, annotation
  format, splits, and class definitions.

- `requirements.txt`  
  Exact Python dependencies (generated via `pip freeze`).

---

## Setup

See `docs/ENVIRONMENT.md` for detailed environment setup instructions.

