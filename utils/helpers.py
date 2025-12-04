"""
Small utility helpers: time formatting, geometry helpers.
"""
from datetime import datetime
import math
from typing import List, Tuple

def now_str() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def point_in_polygon(x: float, y: float, polygon: List[Tuple[float, float]]) -> bool:
    """
    Ray casting algorithm for point-in-polygon.
    polygon: list of (x,y) tuples
    """
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersect = ((yi > y) != (yj > y)) and \
                    (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi)
        if intersect:
            inside = not inside
        j = i
    return inside

def bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def area(bbox):
    x1,y1,x2,y2 = bbox
    return max(0, x2-x1) * max(0, y2-y1)
