"""
Displays images with only bounding box annotations for each text line.
Draws rectangles around each detected text line in the manuscript images.
"""
from pycocotools.coco import COCO
import skimage.io as io
import matplotlib.pyplot as plt
import matplotlib.patches as patches

coco = COCO('U-DIADS-TL/textlines.json')

# change these to browse different manuscripts/splits
MANUSCRIPT = "Latin2"
SPLIT      = "training"

catIds = coco.getCatIds(catNms=[SPLIT], supNms=[MANUSCRIPT])
imgIds = coco.getImgIds(catIds=catIds)
images = coco.loadImgs(imgIds)

fig, axes = plt.subplots(1, len(images), figsize=(6 * len(images), 10))
if len(images) == 1:
    axes = [axes]

for ax, image in zip(axes, images):
    I = io.imread(image['file_name'])
    ax.imshow(I)
    ax.axis('off')
    ax.set_title(image['file_name'].split('/')[-1])

    annIds = coco.getAnnIds(imgIds=image['id'])
    anns   = coco.loadAnns(annIds)

    for ann in anns:
        x, y, w, h = ann['bbox']
        rect = patches.Rectangle((x, y), w, h,
                                  linewidth=1, edgecolor='red', facecolor='none')
        ax.add_patch(rect)

plt.suptitle(f"{MANUSCRIPT} — {SPLIT} ({len(images)} images, bbox only)")
plt.tight_layout()
plt.show()
