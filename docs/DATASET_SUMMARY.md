# UOS Maize / Beets Dataset (COCO format)

This document provides an overview of the UOS maize and beets datasets used in
the REFRAME project, including dataset structure, annotation format, available
splits, and class definitions.

---

## Dataset Structure

The dataset is organized into two subsets:

- `beets/`
- `maize/`

Each subset contains:
- `images/`  
  TIFF image files (`.tif`)
- `annotations.json`  
  COCO-style annotation file with instance segmentations

No explicit `train/val/test` directory structure is present.

---

## Splits and Ground-Truth Availability

Based on the image filenames and annotation metadata, the provided data corresponds to a **validation split**.

| Dataset | #Images | #Annotations | Ground truth available |
|-------|--------:|-------------:|------------------------|
| beets | 40 | 611 | Yes (COCO instance segmentation) |
| maize | 59 | 820 | Yes (COCO instance segmentation) |

All images listed in the annotation files contain at least one ground-truth
annotation.

For YOLO inference experiments, a **subset of 19 images per dataset** was used.
This subset does not include the full set of annotated images.

---

## Classes (10)

The dataset defines 10 classes, grouped into crops and weeds:

### Crops
0. beets  
1. maize  

### Weeds
2. capbp  
3. cheal  
4. cirar  
5. match  
6. other_weeds  
7. grasses  
8. steme  
9. vioar  

---

## Annotation Type

- **Task type:** Instance segmentation  
- **Annotation format:** COCO instance segmentation 
- **Segmentation:** Polygon-based instance masks  
- **Bounding boxes:** Available per instance  

Annotations are stored as polygon coordinates in COCO JSON format and are not
human-readable without visualization tools.

---

## Remarks

- Only validation data is available in the provided dataset.
- No training or test splits were included.

