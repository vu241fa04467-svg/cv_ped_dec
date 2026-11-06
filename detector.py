"""
Pedestrian detection engine.
Backend 1: HOG + SVM  -> cv2.HOGDescriptor_getDefaultPeopleDetector()  (classical, no download)
Backend 2: YOLOv8n    -> ultralytics (optional, auto-downloads yolov8n.pt on first run)
"""
import cv2
import numpy as np


def _nms(boxes, scores, thr):
    """boxes: list of [x1,y1,x2,y2]  ->  non-maximum suppression."""
    if not boxes:
        return []
    xywh = [[x1, y1, x2 - x1, y2 - y1] for (x1, y1, x2, y2) in boxes]
    idxs = cv2.dnn.NMSBoxes(xywh, scores, 0.0, thr)
    if len(idxs) == 0:
        return []
    idxs = np.array(idxs).flatten()
    return [(int(boxes[i][0]), int(boxes[i][1]),
             int(boxes[i][2]), int(boxes[i][3]), float(scores[i])) for i in idxs]


class PedestrianDetector:
    def __init__(self, backend="hog", score_thr=0.35, nms_thr=0.40):
        self.backend = backend
        self.score_thr = score_thr
        self.nms_thr = nms_thr

        if backend == "hog":
            self._hog = cv2.HOGDescriptor()
            self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        elif backend == "yolo":
            from ultralytics import YOLO          # lazy import
            self._model = YOLO("yolov8n.pt")
        else:
            raise ValueError(f"Unknown backend: {backend}")

    # ---------------- public API ----------------
    def detect(self, bgr):
        """Returns list of (x1, y1, x2, y2, score)."""
        return self._detect_hog(bgr) if self.backend == "hog" else self._detect_yolo(bgr)

    # ---------------- HOG + SVM ----------------
    def _detect_hog(self, bgr):
        h, w = bgr.shape[:2]
        scale = 1.0
        img = bgr
        if w > 800:                                # downscale for speed
            scale = 800.0 / w
            img = cv2.resize(bgr, (int(w * scale), int(h * scale)))

        rects, weights = self._hog.detectMultiScale(
            img, winStride=(8, 8), padding=(8, 8), scale=1.05)

        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        boxes, scores = [], []
        for (x, y, bw, bh), wt in zip(rects, weights):
            if wt < self.score_thr:
                continue
            boxes.append([x / scale, y / scale, (x + bw) / scale, (y + bh) / scale])
            scores.append(float(wt))
        return _nms(boxes, scores, self.nms_thr)

    # ---------------- YOLOv8 ----------------
    def _detect_yolo(self, bgr):
        res = self._model.predict(bgr, conf=0.35, classes=[0], verbose=False)[0]  # class 0 = person
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            out.append((int(x1), int(y1), int(x2), int(y2), float(b.conf[0])))
        return out


# ---------------- drawing helper ----------------
def draw_boxes(bgr, boxes):
    out = bgr.copy()
    for (x1, y1, x2, y2, s) in boxes:
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"Person {s:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 6, y1), (0, 255, 0), -1)
        cv2.putText(out, label, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.rectangle(out, (8, 8), (250, 46), (0, 0, 0), -1)
    cv2.putText(out, f"Pedestrians: {len(boxes)}", (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2, cv2.LINE_AA)
    return out
