"""
Simple centroid tracker: assigns IDs to detections by nearest centroid.

Not as robust as deep-sort, but keeps the package dependency light
and makes it easier to understand. You can swap this with deep-sort later.
"""
from typing import Dict, Tuple, List
import numpy as np
from utils.helpers import bbox_center
import time

class CentroidTracker:
    def __init__(self, max_lost: int = 30):
        self.next_object_id = 0
        self.objects: Dict[int, Tuple[float, float]] = {}  # id -> centroid
        self.lost: Dict[int, int] = {}  # id -> number lost frames
        self.max_lost = max_lost

    def update(self, bboxes: List[Tuple[int,int,int,int]]):
        """
        bboxes: list of (x1,y1,x2,y2)
        returns dict of id -> bbox
        """
        input_centroids = [bbox_center(b) for b in bboxes]
        outputs = {}

        if len(self.objects) == 0:
            for c, bb in zip(input_centroids, bboxes):
                oid = self.next_object_id
                self.objects[oid] = c
                self.lost[oid] = 0
                outputs[oid] = bb
                self.next_object_id += 1
            return outputs

        # match existing
        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        D = np.linalg.norm(np.array(object_centroids)[:, None] - np.array(input_centroids)[None, :], axis=2)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        matched_rows = set()
        matched_cols = set()
        for r, c in zip(rows, cols):
            if r in matched_rows or c in matched_cols:
                continue
            oid = object_ids[r]
            self.objects[oid] = input_centroids[c]
            self.lost[oid] = 0
            outputs[oid] = bboxes[c]
            matched_rows.add(r)
            matched_cols.add(c)

        # register unmatched input centroids
        for i, bb in enumerate(bboxes):
            if i not in matched_cols:
                oid = self.next_object_id
                self.objects[oid] = input_centroids[i]
                self.lost[oid] = 0
                outputs[oid] = bb
                self.next_object_id += 1

        # mark unmatched existing as lost
        for i, oid in enumerate(object_ids):
            if i not in matched_rows:
                self.lost[oid] += 1

        # remove lost
        to_delete = [oid for oid, lost in self.lost.items() if lost > self.max_lost]
        for oid in to_delete:
            self.objects.pop(oid, None)
            self.lost.pop(oid, None)

        return outputs 