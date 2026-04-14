"""
Exports a human-readable version of textlines.json with indentation and
a summary of polygon coordinates per annotation.
"""
import json

INPUT = "U-DIADS-TL/textlines.json"
OUTPUT = "U-DIADS-TL/only_bbox_coordi_readable.json"

with open(INPUT, "r") as f:
    data = json.load(f)

# Build a readable structure grouped by manuscript > split > image > annotations
readable = {}

# index images and annotations by id
images_by_id = {img["id"]: img for img in data["images"]}
cats_by_id   = {cat["id"]: cat for cat in data["categories"]}

# group annotations by image_id
anns_by_image = {}
for ann in data["annotations"]:
    anns_by_image.setdefault(ann["image_id"], []).append(ann)

for cat in data["categories"]:
    manuscript = cat["supercategory"]
    split      = cat["name"]
    cat_id     = cat["id"]

    # find images belonging to this category via annotations
    image_entries = []
    for img in data["images"]:
        img_anns = anns_by_image.get(img["id"], [])
        if not any(a["category_id"] == cat_id for a in img_anns):
            continue

        ann_summaries = []
        for ann in img_anns:
            if ann["category_id"] != cat_id:
                continue
            poly = ann["segmentation"][0]
            # pair up coordinates for readability
            points = [[poly[i], poly[i+1]] for i in range(0, len(poly), 2)]
            ann_summaries.append({
                "annotation_id": ann["id"],
                "bbox": {
                    "x": ann["bbox"][0],
                    "y": ann["bbox"][1],
                    "width": ann["bbox"][2],
                    "height": ann["bbox"][3]
                }
            })

        image_entries.append({
            "image_id": img["id"],
            "file_name": img["file_name"],
            "width": img["width"],
            "height": img["height"],
            "num_annotations": len(ann_summaries),
            "annotations": ann_summaries
        })

    readable.setdefault(manuscript, {})[split] = {
        "category_id": cat_id,
        "num_images": len(image_entries),
        "images": image_entries
    }

with open(OUTPUT, "w") as f:
    json.dump(readable, f, indent=2)

print(f"Readable JSON saved to: {OUTPUT}")
