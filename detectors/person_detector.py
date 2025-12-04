"""
PersonDetector wraps YOLO inference and returns person detections as
bounding boxes and confidences.

If ultralytics is not available, this module exposes a simple fallback
that returns no detections (so rest of pipeline can still run).
"""
from typing import List, Tuple, Optional
from utils.preamble import log, HAS_YOLO, YOLO
import cv2
import numpy as np

Detection = Tuple[int, int, int, int, float]  # x1,y1,x2,y2,conf

class PersonDetector:
    def __init__(self, model_path: Optional[str] = "yolov8n.pt", device: str = "cpu"):
        self.model_path = model_path
        self.device = device
        self.model = None
        if HAS_YOLO:
            try:
                self.model = YOLO(model_path)
                log.info("Loaded YOLO model from %s", model_path)
            except Exception as e:
                log.error("Failed to load YOLO model: %s", e)
                self.model = None
        else:
            log.warning("YOLO not available — PersonDetector will be a noop.")

    def detect(self, frame: np.ndarray, conf_threshold: float = 0.3) -> List[Detection]:
        """
        Returns list of detections (x1,y1,x2,y2,conf) for class 'person'.
        """
        if self.model is None:
            return []

        results = self.model(frame, verbose=False)
        detections = []
        # ultralytics returns a list; pick first
        for r in results:
            # r.boxes.xyxy, r.boxes.conf, r.boxes.cls
            try:
                boxes = r.boxes
                xyxy = boxes.xyxy.cpu().numpy()  # N x 4
                confs = boxes.conf.cpu().numpy()
                cls = boxes.cls.cpu().numpy().astype(int)
            except Exception:
                # Newer ultralytics may expose different attrs. fallback parsing:
                xyxy = getattr(r, "boxes", [])
                # if parsing fails return empty
                continue

            for (b, c, cl) in zip(xyxy, confs, cls):
                # class 0 is usually person in COCO
                if cl == 0 and c >= conf_threshold:
                    x1, y1, x2, y2 = map(int, b.tolist())
                    detections.append((x1, y1, x2, y2, float(c)))
        return detections 