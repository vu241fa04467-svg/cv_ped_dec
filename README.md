# 🚶 Pedestrian Detection — Local Web App

Module 2, Unit 2 (Object Detection & Classification) — Computer Vision.

## Structure
- `app.py` — Flask server, 3 modes (photo / video / live cam)
- `detector.py` — HOG+SVM (built-in) and optional YOLOv8
- `templates/index.html` — UI + selection bar
- `static/style.css` — styling
- `uploads/`, `outputs/` — auto-created at runtime

## Install
```bash
pip install -r requirements.txt
# Optional deep-learning backend:
pip install ultralytics
```

## Run
```bash
python app.py
```
Then open **http://127.0.0.1:5000**.

## Use
1. Pick a mode in the top bar: **Photo / Video / Live Camera**.
2. Pick a **Detector**: HOG+SVM (default, no download) or YOLOv8n.
3. Photo → upload any image → annotated result with pedestrians + timing.
4. Video → upload clip → processed MP4 with download link.
5. Live Camera → click **Start camera** → real-time boxes from webcam.

## Notes
- HOG+SVM: no training, no download, runs on any laptop CPU.
- YOLOv8n: auto-downloads `yolov8n.pt` (~6 MB) on first use.
- Webcam requires `https://` or `localhost`. `http://127.0.0.1:5000` is fine.
