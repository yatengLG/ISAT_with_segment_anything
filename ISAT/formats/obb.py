# -*- coding: utf-8 -*-
# @Author  : LG

import math

from ISAT.utils.check import calculate_area


def order_obb_points(points):
    """
    Return the four OBB corners in the canonical ISAT order.

    The order is clockwise in image coordinates (y axis points down),
    starting from the top-left-most corner (minimum x, tie-broken by y).
    """
    pts = [(float(point[0]), float(point[1])) for point in points]
    if len(pts) != 4:
        return pts

    start = min(range(4), key=lambda index: (pts[index][0], pts[index][1]))
    clockwise = [pts[(start + index) % 4] for index in range(4)]
    counter_clockwise = [pts[(start - index) % 4] for index in range(4)]

    def signed_area(seq):
        return 0.5 * sum(
            seq[index][0] * seq[(index + 1) % 4][1]
            - seq[(index + 1) % 4][0] * seq[index][1]
            for index in range(4)
        )

    # Positive shoelace area is clockwise in image coordinates (y down).
    return clockwise if signed_area(clockwise) >= 0 else counter_clockwise


def obb_bbox(points):
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def obb_area(points):
    return calculate_area(points)


def rectangle_from_diagonal(point_1, point_2):
    x1, y1 = float(point_1[0]), float(point_1[1])
    x2, y2 = float(point_2[0]), float(point_2[1])
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def calculate_rotation_theta(points):
    """
    Calculate the X-AnyLabeling ``direction`` field for a rotation shape.

    This mirrors X-AnyLabeling's LabelConverter.calculate_rotation_theta so
    exported JSON files carry the same angle convention.
    """
    x1, y1 = points[0]
    x2, y2 = points[1]
    rotation_angle = math.atan2(y2 - y1, x2 - x1)
    rotation_angle_degrees = math.degrees(rotation_angle)
    if rotation_angle_degrees < 0:
        rotation_angle_degrees += 360
    return rotation_angle_degrees / 360 * (2 * math.pi)
