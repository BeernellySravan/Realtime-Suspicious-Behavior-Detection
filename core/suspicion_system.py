"""
SuspicionSystem orchestrates:
- video capture
- detection via PersonDetector
- tracking via CentroidTracker
- analysis via FightDetector and AudioMonitor
- saving suspicious clips or snapshots
"""
import os
import cv2
from typing import Optional, Dict, Tuple, List
from utils.preamble import log
from utils.helpers import now_str
from detectors.person_detector import PersonDetector
from detectors.centroid_tracker import CentroidTracker
from detectors.fight_detector import FightDetector
from detectors.audio_monitor import AudioMonitor
import numpy as np

class SuspicionSystem:
    def __init__(self, args):
        self.source = args.source
        self.save_dir = args.save_dir or "suspicious_clips"
        os.makedirs(self.save_dir, exist_ok=True)
        self.model_path = args.model
        self.device = args.device or "cpu"

        # detectors
        self.detector = PersonDetector(self.model_path, device=self.device)
        self.tracker = CentroidTracker(max_lost=args.max_lost)
        self.fight_detector = FightDetector()
        self.audio_monitor = AudioMonitor() if not args.no_audio else None

        # capture
        self.cap = None
        self.frame_count = 0
        self.fps = args.fps or None
        self.is_running = False

    def start_audio(self):
        if self.audio_monitor:
            self.audio_monitor.start()

    def stop_audio(self):
        if self.audio_monitor:
            self.audio_monitor.stop()

    def open_source(self):
        src = self.source
        # try numeric
        try:
            src_i = int(src)
            src = src_i
        except Exception:
            src = str(src)
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {self.source}")
        if self.fps is None:
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        log.info("Opened source %s with fps=%.2f", self.source, self.fps)

    def run(self):
        self.is_running = True
        self.open_source()
        self.start_audio()

        writer = None
        save_buffer = []
        suspected_objects = set()

        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                log.info("End of stream or cannot fetch frame.")
                break
            self.frame_count += 1
            # run person detector (could be slow on CPU)
            detections = self.detector.detect(frame, conf_threshold=0.35)
            bboxes = [ (x1,y1,x2,y2) for (x1,y1,x2,y2,conf) in detections ]
            # update tracker
            tracked = self.tracker.update(bboxes)  # id -> bbox

            # analyze for fights
            suspicious_ids = self.fight_detector.analyze_frame(frame, tracked)

            # audio check
            audio_flag = False
            if self.audio_monitor:
                audio_flag = self.audio_monitor.is_agitated()

            # if any suspicious or audio_flag -> save short clip/snapshot
            if suspicious_ids or audio_flag:
                # write immediate snapshot
                fname = f"{now_str()}_frame{self.frame_count}.jpg"
                p = os.path.join(self.save_dir, fname)
                cv2.imwrite(p, frame)
                log.info("Saved suspicious snapshot: %s (sids=%s audio=%s)", p, suspicious_ids, audio_flag)

            # draw overlays for visualization
            self._draw_debug(frame, tracked, suspicious_ids, audio_flag)

            # show (optional)
            if os.environ.get("CVIP_DISPLAY", "1") == "1":
                cv2.imshow("CVIP - Press q to quit", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        # cleanup
        self.stop()
        log.info("Shutting down.")

    def _draw_debug(self, frame, tracked: Dict[int, Tuple[int,int,int,int]], suspicious_ids: List[int], audio_flag: bool):
        import cv2
        for oid, bb in tracked.items():
            x1,y1,x2,y2 = bb
            color = (0,255,0)
            if oid in suspicious_ids:
                color = (0,0,255)
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            cv2.putText(frame, f"ID:{oid}", (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        if audio_flag:
            cv2.putText(frame, "Audio:AGITATED", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

    def stop(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        try:
            import cv2
            cv2.destroyAllWindows()
        except Exception:
            pass
        self.stop_audio() 