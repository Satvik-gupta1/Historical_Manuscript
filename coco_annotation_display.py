""" 
Example: load and display the polygon-based line annotations stored in COCO json format.

To install the COCO package:
pip3 install git+https://github.com/philferriere/cocoapi.git#subdirectory=PythonAPI
"""
from pycocotools.coco import COCO
import skimage.io as io
import matplotlib.pyplot as plt
import matplotlib

## uncomment if you get 'UserWarning: FigureCanvasAgg is non-interactive, and thus cannot be shown'
# matplotlib.use('tkagg')

coco = COCO('U-DIADS-TL/textlines.json')

# show available data sets (encoded in the categories and supercategories fields)
cats = coco.loadCats(coco.getCatIds())
for cat in cats:
    print("Manuscript: ", cat["supercategory"], " dataset: ", cat["name"])

# show images and annotations for Latin2 training set
catIds = coco.getCatIds(catNms=["training"], supNms=["Latin2"])
imgIds = coco.getImgIds(catIds = catIds)
images = coco.loadImgs(imgIds)
fig = plt.figure()
for idx, image in enumerate(images):
    I = io.imread(image['file_name'])
    fig.add_subplot(1, len(images), idx+1)
    plt.axis('off')
    plt.imshow(I)
    annIds = coco.getAnnIds(imgIds=image['id'])
    anns = coco.loadAnns(annIds)
    coco.showAnns(anns)
    ## bounding boxes available if needed
    #print(anns[0]["bbox"])

plt.show()
