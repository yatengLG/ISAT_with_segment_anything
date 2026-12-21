# -*- coding: utf-8 -*-
# @Author  : LG

import os

import numpy as np
from PIL import Image

from ISAT.formats.isat import ISAT
from ISAT.formats.obb import obb_area, obb_bbox, order_obb_points


class YOLOOBB(ISAT):
    """
    YOLO oriented bounding box format.

    Every line stores one OBB as:
        class_index x1 y1 x2 y2 x3 y3 x4 y4
    where the four corners are normalized by the image width and height.
    """

    def __init__(self):
        self.keep_crowd = True
        self.ignore_background = False

    def load_one_yolo_obb_txt(
        self, image_path: str, txt_path: str, class_dict: dict = None
    ) -> ISAT.ANNO:
        """
        Load one YOLO OBB txt file as an ISAT annotation.

        Arguments:
            image_path (str): image path, used to obtain the image size.
            txt_path (str): YOLO OBB txt path.
            class_dict (dict): class index to category name mapping.

        Returns:
            ISAT.ANNO: The annotation containing OBB objects.
        """
        anno = self.ANNO()
        anno.info = self.ANNO.INFO()

        image = np.array(Image.open(image_path))
        image_height, image_width = image.shape[:2]
        if image.ndim == 2:
            image_depth = 1
        elif image.ndim == 3:
            image_depth = image.shape[2]
        else:
            image_depth = None

        img_root, img_name = os.path.split(image_path)
        anno.info.description = ""
        anno.info.folder = img_root
        anno.info.name = img_name
        anno.info.width = image_width
        anno.info.height = image_height
        anno.info.depth = image_depth

        objects = []
        group, layer = 1, 1.0

        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 9:
                    continue
                try:
                    class_index = int(parts[0])
                    coords = [float(value) for value in parts[1:9]]
                except ValueError:
                    continue
                if not all(np.isfinite(coords)):
                    continue

                points = [
                    [coords[0] * image_width, coords[1] * image_height],
                    [coords[2] * image_width, coords[3] * image_height],
                    [coords[4] * image_width, coords[5] * image_height],
                    [coords[6] * image_width, coords[7] * image_height],
                ]
                points = order_obb_points(points)

                obj = self.ANNO.OBJ()
                obj.category = (
                    class_index
                    if class_dict is None
                    else class_dict.get(class_index, "UNKNOW")
                )
                obj.group = group
                obj.segmentation = points
                obj.area = obb_area(points)
                obj.layer = layer
                obj.bbox = obb_bbox(points)
                obj.iscrowd = False
                obj.note = ""
                obj.shape_type = "obb"

                group += 1
                objects.append(obj)

        anno.objs = tuple(objects)
        return anno

    def save_one_yolo_obb_txt(
        self,
        anno: ISAT.ANNO,
        save_path: str,
        cates_index_dict: dict,
        ignore_background: bool = None,
    ) -> bool:
        """
        Save one ISAT annotation as a YOLO OBB txt file.

        Arguments:
            anno (ISAT.ANNO): the annotation.
            save_path (str): path of the txt file.
            cates_index_dict (dict): category name to class index mapping.
            ignore_background (bool): whether to skip __background__ objects.
        """
        if ignore_background is None:
            ignore_background = self.ignore_background

        width = anno.info.width
        height = anno.info.height

        with open(save_path, "w", encoding="utf-8") as f:
            for obj in anno.objs:
                if getattr(obj, "shape_type", "polygon") != "obb":
                    continue
                if ignore_background and obj.category == "__background__":
                    continue
                if not self.keep_crowd and obj.iscrowd:
                    continue

                class_index = cates_index_dict.get(obj.category)
                if class_index is None:
                    continue

                points = order_obb_points(obj.segmentation)
                if len(points) != 4:
                    continue

                values = []
                for x, y in points:
                    values.extend([x / width, y / height])
                f.write("{} {}\n".format(class_index, " ".join(str(v) for v in values)))
        return True
