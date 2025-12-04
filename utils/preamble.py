"""
Shared imports and soft feature detection.

Put environment checks and optional imports here so other modules import
from a single place and handle missing optional dependencies gracefully.
"""
import sys
import os
import logging
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("cvip_mod")

# Try optional heavy imports and expose flags
try:
    from ultralytics import YOLO
    HAS_YOLO = True
except Exception as e:
    YOLO = None
    HAS_YOLO = False
    log.warning("ultralytics (YOLO) not available: %s", e)

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except Exception as e:
    mp = None
    HAS_MEDIAPIPE = False
    log.warning("mediapipe not available: %s", e)

try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except Exception as e:
    sd = None
    HAS_SOUNDDEVICE = False
    log.warning("sounddevice not available: %s", e)

# OpenCV import
try:
    import cv2
except Exception as e:
    log.error("OpenCV (cv2) is required but not installed: %s", e)
    raise
