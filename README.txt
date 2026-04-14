U-DIADS-TL: a Novel Dataset for Text Line Segmentation in Historical Manuscripts
https://sites.google.com/view/avml-lab-udiadstl/home

Dataset structure:
U-DIADS-TL
  +-- Latin14396                     # first manuscript
  |   +-- img-Latin14396             # original images
  |   |    +-- test
  |   |    +-- training
  |   |    +-- validation
  |   +-- text-line-gt-Latin14396    # binary masks
  |        +-- test
  |        +-- training
  |        +-- validation      
  +-- Latin2                         # second manuscript...
  +-- Syr341                         # third manuscript...
  +-- textlines.json                 # COCO-formatted textline annotations

File textlines.json contains the polygonal
annotations, encoded in COCO data format (https://cocodataset.org/#format-data).
coco_annotation_display.py shows how to use the COCO python api to read and display
the annotations.


Citation:
If you use this dataset, please cite it appropriately:
<TBD>


License:
Manuscript images are taken from the Gallica digital library (see website for details). These images are
free for non-commercial use, see https://gallica.bnf.fr/accueil/fr/html/conditions-dutilisation-de-gallica
Binary masks, COCO file and python source code are released under CC0

