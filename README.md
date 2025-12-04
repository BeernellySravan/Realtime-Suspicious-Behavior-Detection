# CVIP_mod — Modular refactor of advanced_suspicion_system

## Structure
- `main.py` - CLI entrypoint.
- `core/suspicion_system.py` - Orchestration: ties detectors, tracking, saving.
- `detectors/` - Person detector (YOLO), fight heuristics (MediaPipe), centroid tracker, audio monitor.
- `utils/` - Shared imports and helper functions.

## Quickstart
1. Make a fresh virtualenv (recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt 