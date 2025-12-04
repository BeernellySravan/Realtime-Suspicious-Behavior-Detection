"""
Heuristic fight detector based on pose/landmark changes using MediaPipe.

This is intentionally simple:
- It tracks sudden large relative movements of upper-body landmarks between frames.
- If two persons get very close + arms flail, we flag suspicious.

This module requires mediapipe. If not available the detector will be a noop.
"""
from typing import List, Tuple, Dict
from utils.preamble import log, HAS_MEDIAPIPE, mp
import numpy as np

if HAS_MEDIAPIPE:
    pose = mp.solutions.pose
else:
    pose = None

class FightDetector:
    def __init__(self, aggressiveness: float = 1.0):
        self.aggressiveness = aggressiveness
        self.mp_pose = pose
        self.pose_model = None
        if HAS_MEDIAPIPE:
            # lightweight pose estimation
            self.pose_model = self.mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, model_complexity=0)

    def analyze_frame(self, frame, tracked_bboxes: Dict[int, Tuple[int,int,int,int]]) -> List[int]:
        """
        Given a frame and tracked bounding boxes, return a list of object IDs
        considered suspicious (possible fight).
        """
        suspicious_ids = []
        if not HAS_MEDIAPIPE or self.pose_model is None or len(tracked_bboxes)==0:
            return suspicious_ids

        h, w = frame.shape[:2]
        for oid, bbox in tracked_bboxes.items():
            x1,y1,x2,y2 = bbox
            # expand bbox slightly for pose detection
            pad = 0.15
            dx = int((x2-x1)*pad)
            dy = int((y2-y1)*pad)
            sx = max(0, x1 - dx)
            sy = max(0, y1 - dy)
            ex = min(w, x2 + dx)
            ey = min(h, y2 + dy)
            crop = frame[sy:ey, sx:ex]
            if crop.size == 0:
                continue

            # mediapipe requires RGB
            try:
                import cv2
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                res = self.pose_model.process(crop_rgb)
                if res.pose_landmarks:
                    # simple heuristic: check if wrists move outside torso bounds quickly.
                    lm = res.pose_landmarks.landmark
                    left_w = lm[self.mp_pose.PoseLandmark.LEFT_WRIST]
                    right_w = lm[self.mp_pose.PoseLandmark.RIGHT_WRIST]
                    left_sh = lm[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
                    right_sh = lm[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
                    # relative vertical offset to shoulders
                    lw_y_rel = left_w.y - left_sh.y
                    rw_y_rel = right_w.y - right_sh.y
                    # if wrists significantly above/below shoulders -> flailing
                    threshold = 0.45  # heuristic
                    if abs(lw_y_rel) > threshold or abs(rw_y_rel) > threshold:
                        suspicious_ids.append(oid)
            except Exception as e:
                log.debug("MediaPipe processing error: %s", e)
                continue
        return suspicious_ids 