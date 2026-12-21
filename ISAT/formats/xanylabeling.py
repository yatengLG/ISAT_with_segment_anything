# -*- coding: utf-8 -*-
# @Author  : LG

import os
from json import dump, load

from ISAT.formats.isat import ISAT
from ISAT.formats.obb import (
    calculate_rotation_theta,
    obb_area,
    obb_bbox,
    order_obb_points,
    rectangle_from_diagonal,
)
from ISAT.utils.check import calculate_area


class XANYLABELING(ISAT):
    """
    X-AnyLabeling JSON format.

    Segmentation objects are stored as shapes with ``shape_type`` equal to
    ``polygon``. OBB objects are stored as shapes with ``shape_type`` equal to
    ``rotation`` and four corner points.
    """

    def __init__(self):
        self.keep_crowd = True
        self.last_skipped = 0

    def load_one_xanylabeling_json(self, json_path: str) -> ISAT.ANNO:
        """
        Load one X-AnyLabeling json file as an ISAT annotation.

        Only ``rotation`` shapes (OBB) are loaded; other shapes are skipped.
        """
        anno = self.ANNO()
        anno.info = self.ANNO.INFO()

        with open(json_path, "r", encoding="utf-8") as f:
            dataset = load(f)

        width = dataset.get("imageWidth")
        height = dataset.get("imageHeight")
        if width in (None, -1) or height in (None, -1):
            raise ValueError(
                "X-AnyLabeling json {} does not contain a valid image size.".format(
                    json_path
                )
            )

        image_name = dataset.get("imagePath") or os.path.basename(json_path)
        anno.info.description = "ISAT"
        anno.info.folder = os.path.dirname(json_path)
        anno.info.name = os.path.basename(image_name)
        anno.info.width = width
        anno.info.height = height
        anno.info.depth = None
        anno.info.note = ""

        objects = []
        skipped = 0
        for shape in dataset.get("shapes", []):
            if shape.get("shape_type") != "rotation":
                skipped += 1
                continue

            points = shape.get("points", [])
            if len(points) == 2:
                # Deprecated X-AnyLabeling / LabelMe diagonal rectangle mode.
                points = rectangle_from_diagonal(points[0], points[1])
            if len(points) != 4:
                skipped += 1
                continue

            points = order_obb_points(points)

            group = shape.get("group_id", 0)
            if group is None:
                group = 0
            try:
                group = int(group)
            except (TypeError, ValueError):
                group = 0

            obj = self.ANNO.OBJ()
            obj.category = shape.get("label", "UNKNOW") or "UNKNOW"
            obj.group = group
            obj.segmentation = points
            obj.area = obb_area(points)
            obj.layer = 1
            obj.bbox = obb_bbox(points)
            obj.iscrowd = False
            obj.note = shape.get("description") or ""
            obj.shape_type = "obb"
            objects.append(obj)

        self.last_skipped = skipped
        anno.objs = tuple(objects)
        return anno

    def save_one_xanylabeling_json(self, anno: ISAT.ANNO, json_path: str) -> bool:
        """
        Save one ISAT annotation as an X-AnyLabeling json file.

        Only OBB objects are written, as ``rotation`` shapes.
        """
        xany_anno = {
            "version": "5.2.0.post4 | ISAT to X-AnyLabeling",
            "flags": {},
            "checked": False,
            "shapes": [],
            "imagePath": anno.info.name,
            "imageData": None,
            "imageHeight": anno.info.height,
            "imageWidth": anno.info.width,
        }

        for obj in anno.objs:
            if getattr(obj, "shape_type", "polygon") != "obb":
                continue

            points = order_obb_points(obj.segmentation)
            if len(points) != 4:
                continue

            group_id = obj.group
            if group_id is not None:
                try:
                    group_id = int(group_id)
                except (TypeError, ValueError):
                    group_id = None
            if not group_id:
                group_id = None

            shape = {
                "label": obj.category
                if isinstance(obj.category, str)
                else str(obj.category),
                "score": None,
                "points": [[float(x), float(y)] for x, y in points],
                "group_id": group_id,
                "description": obj.note if obj.note else None,
                "difficult": False,
                "shape_type": "rotation",
                "flags": {},
                "attributes": {},
                "kie_linking": [],
                "direction": calculate_rotation_theta(points),
            }
            xany_anno["shapes"].append(shape)

        with open(json_path, "w", encoding="utf-8") as f:
            dump(xany_anno, f, indent=4, ensure_ascii=False)
        return True

    def load_one_xanylabeling_segmentation_json(self, json_path: str) -> ISAT.ANNO:
        """
        Load one X-AnyLabeling json file as an ISAT segmentation annotation.

        Only ``polygon`` shapes are loaded; other shapes are skipped.
        """
        anno = self.ANNO()
        anno.info = self.ANNO.INFO()

        with open(json_path, "r", encoding="utf-8") as f:
            dataset = load(f)

        width = dataset.get("imageWidth")
        height = dataset.get("imageHeight")
        if width in (None, -1) or height in (None, -1):
            raise ValueError(
                "X-AnyLabeling json {} does not contain a valid image size.".format(
                    json_path
                )
            )

        image_name = dataset.get("imagePath") or os.path.basename(json_path)
        anno.info.description = "ISAT"
        anno.info.folder = os.path.dirname(json_path)
        anno.info.name = os.path.basename(image_name)
        anno.info.width = width
        anno.info.height = height
        anno.info.depth = None
        anno.info.note = ""

        objects = []
        skipped = 0
        for shape in dataset.get("shapes", []):
            if shape.get("shape_type") != "polygon":
                skipped += 1
                continue

            raw_points = shape.get("points", [])
            if len(raw_points) < 3:
                skipped += 1
                continue

            try:
                points = [
                    [float(point[0]), float(point[1])] for point in raw_points
                ]
            except (TypeError, ValueError, IndexError):
                skipped += 1
                continue

            group = shape.get("group_id", 0)
            if group is None:
                group = 0
            try:
                group = int(group)
            except (TypeError, ValueError):
                group = 0

            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            area = shape.get("area", 0)
            if not area:
                area = calculate_area(points)

            obj = self.ANNO.OBJ()
            obj.category = shape.get("label", "UNKNOW") or "UNKNOW"
            obj.group = group
            obj.segmentation = points
            obj.area = area
            obj.layer = shape.get("layer", 1)
            obj.bbox = [min(xs), min(ys), max(xs), max(ys)]
            obj.iscrowd = bool(shape.get("iscrowd", False))
            obj.note = shape.get("description") or shape.get("note") or ""
            obj.shape_type = "polygon"
            objects.append(obj)

        self.last_skipped = skipped
        anno.objs = tuple(objects)
        return anno

    def save_one_xanylabeling_segmentation_json(
        self, anno: ISAT.ANNO, json_path: str
    ) -> bool:
        """
        Save one ISAT annotation as an X-AnyLabeling segmentation json file.

        Only ``polygon`` objects are written.
        """
        xany_anno = {
            "version": "5.2.0.post4 | ISAT to X-AnyLabeling",
            "flags": {},
            "checked": False,
            "shapes": [],
            "imagePath": anno.info.name,
            "imageData": None,
            "imageHeight": anno.info.height,
            "imageWidth": anno.info.width,
        }

        for obj in anno.objs:
            if getattr(obj, "shape_type", "polygon") != "polygon":
                continue

            points = [[float(x), float(y)] for x, y in obj.segmentation]
            if len(points) < 3:
                continue

            group_id = obj.group
            if group_id is not None:
                try:
                    group_id = int(group_id)
                except (TypeError, ValueError):
                    group_id = None
            if not group_id:
                group_id = None

            shape = {
                "label": obj.category
                if isinstance(obj.category, str)
                else str(obj.category),
                "score": None,
                "points": points,
                "group_id": group_id,
                "description": obj.note if obj.note else None,
                "difficult": False,
                "shape_type": "polygon",
                "flags": {},
                "attributes": {},
                "kie_linking": [],
            }
            xany_anno["shapes"].append(shape)

        with open(json_path, "w", encoding="utf-8") as f:
            dump(xany_anno, f, indent=4, ensure_ascii=False)
        return True
