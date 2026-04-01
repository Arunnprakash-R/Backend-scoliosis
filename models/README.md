# Models Drop-In Folder

Paste your existing x-ray and supporting model code here without changing the backend service layer.

Expected examples:

- `inference.py`
- `diagnose.py`
- `cobb_angle.py`
- YOLOv8 / ViT / quantum-hybrid inference modules

The backend auto-detects modules named `models.inference`, `models.xray_inference`, or `models.diagnose` and will call a compatible function such as `analyze_xray`, `predict`, `run`, `infer`, or `main`.
