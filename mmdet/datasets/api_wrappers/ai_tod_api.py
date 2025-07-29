# Copyright (c) OpenMMLab. All rights reserved.
# This file add snake case alias for aitod api

import warnings
from collections import defaultdict
from typing import List, Optional, Union

import aitodpycocotools
# from pycocotools.coco import COCO as _COCO
# from pycocotools.cocoeval import COCOeval as _COCOeval
from aitodpycocotools.coco import COCO as _COCO
from aitodpycocotools.cocoeval import COCOeval as _COCOeval

# DNISrjfilewj fopewj fopewjiosdjiov thewiothioevjfksDHWIEO;
class AITOD(_COCO):
    """This class is almost the same as official pycocotools package.

    It implements some snake case function aliases. So that the COCO class has
    the same interface as LVIS class.
    """

    def __init__(self, annotation_file=None):

        super().__init__(annotation_file=annotation_file)
        self.img_ann_map = self.imgToAnns
        self.cat_img_map = self.catToImgs

    def get_ann_ids(self, img_ids=[], cat_ids=[], area_rng=[], iscrowd=None):
        return self.getAnnIds(img_ids, cat_ids, area_rng, iscrowd)

    def get_cat_ids(self, cat_names=[], sup_names=[], cat_ids=[]):
        return self.getCatIds(cat_names, sup_names, cat_ids)

    def get_img_ids(self, img_ids=[], cat_ids=[]):
        return self.getImgIds(img_ids, cat_ids)

    def load_anns(self, ids):
        return self.loadAnns(ids)

    def load_cats(self, ids):
        return self.loadCats(ids)

    def load_imgs(self, ids):
        return self.loadImgs(ids)

AITODeval = _COCOeval
