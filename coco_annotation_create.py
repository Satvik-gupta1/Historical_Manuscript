"""
This file is used to create the COCO-formatted json file containing the line segmentations in polygonal format.
Polygons are created from the connected components found in the binary images stored in the "text-line-gt-*" folders.
Manuscripts and data sets are encoded in the category and supercategory names.
"""

import os
import json
import cv2
import numpy as np

DATASET_FOLDER = "./U-DIADS-TL"
categories = [
    {"supercategory": "Latin14396", "name": "test", "id": 1},
    {"supercategory": "Latin14396", "name": "training", "id": 2},
    {"supercategory": "Latin14396", "name": "validation", "id": 3},
    {"supercategory": "Latin2", "name": "test", "id": 4},
    {"supercategory": "Latin2", "name": "training", "id": 5},
    {"supercategory": "Latin2", "name": "validation", "id": 6},
    {"supercategory": "Syr341", "name": "test", "id": 7},
    {"supercategory": "Syr341", "name": "training", "id": 8},
    {"supercategory": "Syr341", "name": "validation", "id": 9}
]

# extract polygons from connected components - one per line
def get_cv_polygons(img):
    _,img_bw = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY)
    contours,_=cv2.findContours(img_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polyapprox_list = []
    for cnt in contours:
        polyapprox = cv2.approxPolyDP(cnt, 3, True)
        polyapprox_list.append(polyapprox.flatten().tolist())
    return polyapprox_list

# compute bounding box from a polygon (formatted as [x1,y1,x2,y2,x3,y3...])
def get_bbox_from_poly(poly):
    xmin = np.min(poly[0::2]).item()
    xmax = np.max(poly[0::2]).item()
    ymin = np.min(poly[1::2]).item()
    ymax = np.max(poly[1::2]).item()
    return [xmin, ymin, xmax - xmin, ymax - ymin]

# create the two main lists: the list of images and the list of annotations
def get_coco_lists(root):
    annotation_list = []
    images_list = []

    for cat in categories:
        mask_folder = os.path.join(root, cat['supercategory'], 'text-line-gt-' + cat['supercategory'], cat['name'])
        orig_folder = os.path.join(root, cat['supercategory'], 'img-' + cat['supercategory'], cat['name'])
        files = [ f for f in os.listdir(mask_folder) if os.path.isfile(os.path.join(mask_folder, f)) ]

        for file in files:
            if not '.png' in file:
                continue
            file_path = os.path.join(mask_folder, file)
            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            image_data = {
                "id": len(images_list) + 1,
                "file_name": os.path.join(orig_folder, file.replace(".png", ".jpg")),  # let's address the original jpg file, not the b/w png mask
                "height": img.shape[0],
                "width": img.shape[1]
            }
            images_list.append(image_data)
            polygons = get_cv_polygons(img)
            for poly in polygons:
                annotation = {
                    "id": len(annotation_list) + 1,
                    "image_id": len(images_list),
                    "category_id": cat["id"],
                    "segmentation": [poly],
                    "bbox": get_bbox_from_poly(poly),
                    "iscrowd": 0
                }
                annotation_list.append(annotation)

    return annotation_list, images_list

# main
annotations_list, images_list = get_coco_lists(DATASET_FOLDER)
coco_data = {
    "info": {
        "year": 2025,
        "version": "1.0",
        "description": "U-DIADS-TL: a novel dataset for text line segmentation in historical manuscripts",
        "contributor": "avml lab",
        "url": "https://sites.google.com/view/avml-lab-udiadstl/home",
    },
    "images": images_list,
    "annotations": annotations_list,
    "categories": categories
}
with open( os.path.join(DATASET_FOLDER, "textlines.json"), "w") as f:
    json.dump(coco_data, f)

