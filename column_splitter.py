"""
Splits a manuscript image into column crops with AUTO column detection.
Uses elbow method on K-means inertia to find the optimal number of columns.

Outputs per column:
  - output/<manuscript>_<image>_col_<n>.jpg
  - output/<manuscript>_<image>_col_<n>.json
"""

import json
import os
import numpy as np
import cv2
from sklearn.cluster import KMeans

# ── config ────────────────────────────────────────────────────────────────────
JSON_PATH   = "U-DIADS-TL/textlines.json"
IMAGE_ID    = 62       # change to any image id
MAX_COLUMNS = 6       # upper bound for column search
PADDING     = 10      # px padding around each column crop
OUTPUT_DIR  = "output"
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(JSON_PATH) as f:
    coco = json.load(f)

images_by_id = {img["id"]: img for img in coco["images"]}
cats_by_id   = {cat["id"]: cat for cat in coco["categories"]}

image_info = images_by_id[IMAGE_ID]
file_name  = image_info["file_name"]
img_stem   = os.path.splitext(os.path.basename(file_name))[0]
manuscript = cats_by_id[next(
    a["category_id"] for a in coco["annotations"] if a["image_id"] == IMAGE_ID
)]["supercategory"]

print(f"Image : {file_name}")
print(f"Size  : {image_info['width']} x {image_info['height']}")

anns = [a for a in coco["annotations"] if a["image_id"] == IMAGE_ID]
print(f"Lines : {len(anns)}")

# ── 1. x_center for each bbox ────────────────────────────────────────────────
x_centers = np.array([
    [(ann["bbox"][0] + ann["bbox"][0] + ann["bbox"][2]) / 2]
    for ann in anns
])

# ── 2. auto-detect column count via elbow method ─────────────────────────────
def detect_columns(x_centers, max_k):
    max_k = min(max_k, len(x_centers))
    inertias = []
    for k in range(1, max_k + 1):
        km = KMeans(n_clusters=k, random_state=0, n_init="auto")
        km.fit(x_centers)
        inertias.append(km.inertia_)

    if len(inertias) == 1:
        return 1

    # normalise inertia drop and find elbow
    inertias = np.array(inertias)
    drops    = inertias[:-1] - inertias[1:]          # absolute drop per extra cluster
    rel_drop = drops / (inertias[:-1] + 1e-9)        # relative drop

    # elbow = last k where relative drop is still > 20% of the max drop
    threshold = 0.20 * rel_drop.max()
    elbow_k   = 1
    for i, rd in enumerate(rel_drop):
        if rd >= threshold:
            elbow_k = i + 2   # +2 because drops[i] is between k=i+1 and k=i+2

    print(f"Inertias : {[round(v) for v in inertias]}")
    print(f"Rel drops: {[round(v, 3) for v in rel_drop]}")
    print(f"Detected columns: {elbow_k}")
    return elbow_k

n_columns = detect_columns(x_centers, MAX_COLUMNS)

# ── 3. final clustering with detected k ──────────────────────────────────────
kmeans = KMeans(n_clusters=n_columns, random_state=0, n_init="auto")
labels = kmeans.fit_predict(x_centers)

# sort labels left-to-right
cluster_order = np.argsort(kmeans.cluster_centers_.flatten())
label_map     = {old: new for new, old in enumerate(cluster_order)}
labels        = np.array([label_map[l] for l in labels])

# ── 4. read image ─────────────────────────────────────────────────────────────
img = cv2.imread(file_name)
if img is None:
    raise FileNotFoundError(f"Could not read image: {file_name}")
img_h, img_w = img.shape[:2]

# ── 5. crop + save per column ─────────────────────────────────────────────────
for col_idx in range(n_columns):
    col_anns = [anns[i] for i, l in enumerate(labels) if l == col_idx]

    x1_col = min(ann["bbox"][0]                  for ann in col_anns)
    y1_col = min(ann["bbox"][1]                  for ann in col_anns)
    x2_col = max(ann["bbox"][0] + ann["bbox"][2] for ann in col_anns)
    y2_col = max(ann["bbox"][1] + ann["bbox"][3] for ann in col_anns)

    x1_p = max(0,     x1_col - PADDING)
    y1_p = max(0,     y1_col - PADDING)
    x2_p = min(img_w, x2_col + PADDING)
    y2_p = min(img_h, y2_col + PADDING)

    crop      = img[y1_p:y2_p, x1_p:x2_p]
    crop_name = f"{manuscript}_{img_stem}_col_{col_idx + 1}of{n_columns}"
    cv2.imwrite(os.path.join(OUTPUT_DIR, crop_name + ".jpg"), crop)

    col_anns_sorted = sorted(col_anns, key=lambda a: a["bbox"][1])

    local_anns = []
    for ann in col_anns_sorted:
        local_anns.append({
            "annotation_id": ann["id"],
            "bbox_global": {
                "x": ann["bbox"][0], "y": ann["bbox"][1],
                "width": ann["bbox"][2], "height": ann["bbox"][3]
            },
            "bbox_local": {
                "x": ann["bbox"][0] - x1_p,
                "y": ann["bbox"][1] - y1_p,
                "width": ann["bbox"][2],
                "height": ann["bbox"][3]
            }
        })

    col_json = {
        "source_image": file_name,
        "image_id": IMAGE_ID,
        "manuscript": manuscript,
        "total_columns_detected": n_columns,
        "column": col_idx + 1,
        "crop_region": {"x": x1_p, "y": y1_p, "width": x2_p - x1_p, "height": y2_p - y1_p},
        "num_lines": len(local_anns),
        "lines": local_anns
    }

    with open(os.path.join(OUTPUT_DIR, crop_name + ".json"), "w") as f:
        json.dump(col_json, f, indent=2)

    print(f"  Col {col_idx + 1}: {len(col_anns):3d} lines → {crop_name}.jpg + .json")

print(f"\nDone. {n_columns} columns saved to: {OUTPUT_DIR}/")
