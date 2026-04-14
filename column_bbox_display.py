"""
Displays a cropped column image with bounding boxes drawn around each text line,
using the local coordinates from the column JSON file.
"""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import skimage.io as io

IMAGE_PATH = "output/Latin14396_038_col_2.jpg"
JSON_PATH  = "output/Latin14396_038_col_2.json"

with open(JSON_PATH) as f:
    data = json.load(f)

img = io.imread(IMAGE_PATH)

fig, ax = plt.subplots(1, figsize=(6, 14))
ax.imshow(img)
ax.axis("off")

for line in data["lines"]:
    x = line["bbox_local"]["x"]
    y = line["bbox_local"]["y"]
    w = line["bbox_local"]["width"]
    h = line["bbox_local"]["height"]
    ax.add_patch(patches.Rectangle((x, y), w, h,
                                   linewidth=1, edgecolor="red", facecolor="none"))

ax.set_title(f"{data['manuscript']} | col {data['column']} | {data['num_lines']} lines")
plt.tight_layout()
plt.show()
