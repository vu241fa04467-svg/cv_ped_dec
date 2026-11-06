import base64
import os
import time
import uuid

import cv2
import numpy as np
from flask import (Flask, jsonify, render_template, request,
                   send_from_directory)

from detector import PedestrianDetector, draw_boxes

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024      # 300 MB
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.config["TEMPLATES_AUTO_RELOAD"] = True


@app.after_request
def no_cache(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
DIST_DIR = os.path.join(BASE_DIR, "frontend", "dist")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- detector cache (one instance per backend) ----------
_DETECTORS = {}


def get_detector(name="hog"):
    if name not in _DETECTORS:
        _DETECTORS[name] = PedestrianDetector(backend=name)
    return _DETECTORS[name]


# ---------- helpers ----------
def _b64_jpeg(img, quality=90):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def _open_writer(path, fps, size):
    """Use an MP4-compatible encoder that is reliable in Chromium-based browsers."""
    for codec in ("mp4v", "MJPG", "XVID"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, size)
        if w.isOpened():
            return w
        w.release()
    raise RuntimeError("No usable video codec found on this machine")


# ============================================================
# ROUTES
# ============================================================
@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def index(path):
    if path.startswith("api/"):
        return jsonify({"ok": False, "error": "Not found"}), 404
    if path.startswith("outputs/"):
        return send_from_directory(OUTPUT_DIR, path.split("outputs/", 1)[1])

    if os.path.isdir(DIST_DIR):
        safe_path = path.replace("\\", "/").strip("/") if path else ""
        if safe_path in ("", "."):
            return send_from_directory(DIST_DIR, "index.html")
        if any(part == ".." for part in safe_path.split("/")):
            return send_from_directory(DIST_DIR, "index.html")
        file_path = os.path.join(DIST_DIR, *safe_path.split("/"))
        if os.path.isfile(file_path):
            return send_from_directory(DIST_DIR, safe_path)
        return send_from_directory(DIST_DIR, "index.html")

    return render_template("index.html")


@app.route("/api/health")
def health():
    """Tells the frontend which detectors are actually available."""
    backends = ["hog"]
    try:
        import ultralytics  # noqa: F401
        backends.append("yolo")
    except Exception:
        pass
    return jsonify(ok=True, backends=backends)


# -------------------- 1. PHOTO --------------------
@app.route("/api/image", methods=["POST"])
def api_image():
    f = request.files.get("image")
    backend = request.form.get("backend", "hog")
    if f is None:
        return jsonify(ok=False, error="No image uploaded"), 400

    data = np.frombuffer(f.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(ok=False, error="Could not decode image"), 400

    try:
        det = get_detector(backend)
        t0 = time.time()
        boxes = det.detect(img)
        ms = round((time.time() - t0) * 1000, 1)
    except Exception as e:
        return jsonify(ok=False, error=str(e)), 500

    out = draw_boxes(img, boxes)
    return jsonify(ok=True, image=_b64_jpeg(out), count=len(boxes),
                   ms=ms, width=img.shape[1], height=img.shape[0])


# -------------------- 2. VIDEO --------------------
@app.route("/api/video", methods=["POST"])
def api_video():
    f = request.files.get("video")
    backend = request.form.get("backend", "hog")
    if f is None:
        return jsonify(ok=False, error="No video uploaded"), 400

    in_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}.mp4")
    f.save(in_path)

    out_name = f"{uuid.uuid4().hex}.mp4"
    out_path = os.path.join(OUTPUT_DIR, out_name)

    cap = None
    writer = None
    try:
        det = get_detector(backend)
        skip = 3 if backend == "hog" else 1     # HOG is slow -> detect every 3rd frame

        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            raise RuntimeError("Cannot open video file")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or fps <= 0:
            fps = 25.0

        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Video has no readable frames")

        h, w = frame.shape[:2]
        max_w = 960                              # keep processing fast
        if w > max_w:
            s = max_w / w
            w, h = int(w * s), int(h * s)

        writer = _open_writer(out_path, fps, (w, h))

        t0 = time.time()
        idx = total_peds = max_peds = 0
        boxes = []

        while frame is not None:
            if frame.shape[1] != w or frame.shape[0] != h:
                frame = cv2.resize(frame, (w, h))

            if idx % skip == 0:
                boxes = det.detect(frame)
                total_peds += len(boxes)
                max_peds = max(max_peds, len(boxes))

            writer.write(draw_boxes(frame, boxes))
            idx += 1

            ok, frame = cap.read()
            if not ok:
                frame = None

        elapsed = round(time.time() - t0, 2)

    except Exception as e:
        return jsonify(ok=False, error=str(e)), 500
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if os.path.exists(in_path):
            os.remove(in_path)

    return jsonify(ok=True,
                   video_url=f"/outputs/{out_name}",
                   frames=idx, seconds=elapsed,
                   detections=total_peds, peak=max_peds,
                   fps=round(idx / max(elapsed, 1e-6), 1))


# -------------------- 3. LIVE CAMERA --------------------
@app.route("/api/frame", methods=["POST"])
def api_frame():
    payload = request.get_json(silent=True) or {}
    data_url = payload.get("image", "")
    backend = payload.get("backend", "hog")
    if "," not in data_url:
        return jsonify(ok=False, error="Bad frame data"), 400

    raw = base64.b64decode(data_url.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(ok=False, error="Could not decode frame"), 400

    try:
        det = get_detector(backend)
        t0 = time.time()
        boxes = det.detect(img)
        ms = round((time.time() - t0) * 1000, 1)
    except Exception as e:
        return jsonify(ok=False, error=str(e)), 500

    return jsonify(ok=True, image=_b64_jpeg(draw_boxes(img, boxes), 75),
                   count=len(boxes), ms=ms)


# -------------------- output files --------------------
@app.route("/outputs/<path:name>")
def outputs(name):
    return send_from_directory(OUTPUT_DIR, name)


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True, use_reloader=False)
