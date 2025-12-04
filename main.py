"""
CLI entrypoint for cvip_mod.
"""
import argparse
from core.suspicion_system import SuspicionSystem
from utils.preamble import log

def parse_args():
    parser = argparse.ArgumentParser(description="CVIP Modular Suspicion System")
    parser.add_argument("--source", type=str, default="0", help="Video source. 0 for webcam or path to video file.")
    parser.add_argument("--save-dir", type=str, default="suspicious_clips", help="Directory to save suspicious snapshots/clips.")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Path to YOLO model file.")
    parser.add_argument("--device", type=str, default="cpu", help="Device for model (cpu/gpu).")
    parser.add_argument("--fps", type=float, default=None, help="Assumed FPS if source does not provide any.")
    parser.add_argument("--no-audio", action="store_true", help="Disable audio monitoring.")
    parser.add_argument("--max-lost", type=int, default=30, help="Frames to tolerate lost objects in tracker.")
    return parser.parse_args()

def main():
    args = parse_args()
    log.info("Starting CVIP_mod with args: %s", args)
    system = SuspicionSystem(args)
    try:
        system.run()
    except KeyboardInterrupt:
        log.info("Interrupted by user.")
    finally:
        system.stop()
        log.info("Exited.")

if __name__ == "__main__":
    main() 