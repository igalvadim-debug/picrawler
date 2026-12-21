"""Simple face identification for the robot camera (OpenCV Haar + LBPH).

Photos: examples/faces/<name>/*.jpg  (folder name in lowercase, e.g. 'kirill').
2-5 clear, front-facing photos of the person are enough; drop more in later.
Nothing to train or install: the model is built from the photos at runtime and
rebuilt when the folder was empty at the previous try.
"""
import os
import time

import cv2
import numpy as np

CASCADE = "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"
CROP = (120, 120)
# LBPH distance: 0 = identical, same person usually < 65, another person > 80
DEFAULT_MAX_DISTANCE = 65.0
MIN_FACE = 60            # smallest face width in pixels in the 640x480 frame

# age estimate (ONNX model zoo, Levi & Hassner, trained on Adience); no photos needed
AGE_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "models", "age_googlenet.onnx")
AGE_CLASSES = ("(0-2)", "(4-6)", "(8-12)", "(15-20)", "(25-32)", "(38-43)", "(48-53)", "(60-100)")
CHILD_CLASSES = 3        # classes 0..2 = up to 12 years
CHILD_MIN_PROB = 0.5     # child probability needed to treat the face as a child


class FaceID:
    def __init__(self, folder, names=("kirill",), max_distance=DEFAULT_MAX_DISTANCE):
        self.folder = folder
        self.names = tuple(n.lower() for n in names)
        self.max_distance = float(max_distance)
        self._cascade = cv2.CascadeClassifier(CASCADE)
        self._model = None
        self._samples = 0
        self._last_try = 0.0
        self._stamp = None
        self._age_sess = None
        self._age_failed = False

    # ── model ────────────────────────────────────────────────────────

    def _photos(self):
        out = []
        for name in self.names:
            d = os.path.join(self.folder, name)
            if not os.path.isdir(d):
                continue
            for fn in sorted(os.listdir(d)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")) and not fn.startswith("."):
                    out.append((name, os.path.join(d, fn)))
        return out

    def _stamp_of(self, photos):
        return tuple((n, os.path.getmtime(p), os.path.getsize(p)) for n, p in photos)

    def _crop(self, gray, box):
        x, y, w, h = box
        return cv2.resize(gray[y:y + h, x:x + w], CROP)

    def _detect_weighted(self, gray):
        """Haar faces as [(box, cascade_weight)]; higher weight = more face-like."""
        res = self._cascade.detectMultiScale3(gray, scaleFactor=1.1, minNeighbors=5,
                                              minSize=(MIN_FACE, MIN_FACE), outputRejectLevels=True)
        faces, weights = res[0], res[2]
        if len(faces) == 0:
            return []
        return [(tuple(int(v) for v in b), float(w)) for b, w in zip(faces, weights)]

    def _detect(self, gray):
        return [b for b, _w in self._detect_weighted(gray)]

    def _build(self, photos):
        crops, labels = [], []
        for name, path in photos:
            img = cv2.imread(path)
            if img is None:
                print("[face] cannot read %s" % path, flush=True)
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            boxes = self._detect(gray)
            if not boxes:                      # close-up photo: use the whole picture
                boxes = [(0, 0, gray.shape[1], gray.shape[0])]
            for box in boxes[:2]:
                crops.append(self._crop(gray, box))
                labels.append(self.names.index(name))
        if not crops:
            self._model = None
            self._samples = 0
            return
        model = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
        model.train(crops, np.array(labels, dtype=np.int32))
        self._model = model
        self._samples = len(crops)
        used = sorted(set(labels))
        print("[face] model ready: %d face samples (%s)" % (
            self._samples, ", ".join(self.names[i] for i in used)), flush=True)

    def _ensure(self):
        """Build the model from the photos; also pick up added/removed photos."""
        photos = self._photos()
        stamp = self._stamp_of(photos)
        if self._model is not None and stamp == self._stamp:
            return
        now = time.time()
        if now - self._last_try < 5.0:
            return
        self._last_try = now
        try:
            self._build(photos)
        except Exception as exc:
            print("[face] build failed: %s" % exc, flush=True)
            self._model = None
        self._stamp = stamp

    @property
    def enabled(self):
        self._ensure()
        return self._model is not None

    @property
    def samples(self):
        return self._samples

    # ── recognition ──────────────────────────────────────────────────

    def identify(self, bgr):
        """BGR frame -> (name, distance) of the best match below the threshold, else None."""
        self._ensure()
        if self._model is None or bgr is None or getattr(bgr, "size", 0) == 0:
            return None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        best = None
        for box in self._detect(gray):
            label, dist = self._model.predict(self._crop(gray, box))
            name = self.names[int(label)]
            ok = dist <= self.max_distance
            print("[face] face on camera: %s dist=%.1f %s" % (
                name, dist, "MATCH" if ok else "no match"), flush=True)
            if ok and (best is None or dist < best[1]):
                best = (name, float(dist))
        return best

    def identify_file(self, path):
        img = self.load(path)
        if img is None:
            return None
        return self.identify(img)

    @staticmethod
    def load(path):
        """Read an image file as BGR array, or None."""
        try:
            return cv2.imread(path)
        except Exception:
            return None

    # ── age estimate: a child counts as Kirill (no photos needed) ────

    def _age_session(self):
        if self._age_sess is None and not self._age_failed:
            if not os.path.isfile(AGE_MODEL):
                print("[face] age model missing: %s" % AGE_MODEL, flush=True)
                self._age_failed = True
            else:
                try:
                    import onnxruntime as ort
                    so = ort.SessionOptions()
                    so.intra_op_num_threads = 2
                    self._age_sess = ort.InferenceSession(
                        AGE_MODEL, so, providers=["CPUExecutionProvider"])
                    print("[face] age model ready", flush=True)
                except Exception as exc:
                    print("[face] age model failed: %s" % exc, flush=True)
                    self._age_failed = True
        return self._age_sess

    def age_guess(self, bgr):
        """BGR frame -> {'label', 'child_prob', 'is_child', 'box'} for the largest face, or None."""
        sess = self._age_session()
        if sess is None or bgr is None or getattr(bgr, "size", 0) == 0:
            return None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        found = self._detect_weighted(gray)
        if not found:
            return None
        # the strongest Haar hit, not the largest box (big background patches are false hits)
        (x, y, w, h), weight = max(found, key=lambda fw: fw[1])
        # a little margin around the face, square crop like the training data
        m = int(0.15 * max(w, h))
        H, W = bgr.shape[:2]
        x0, y0 = max(0, x - m), max(0, y - m)
        x1, y1 = min(W, x + w + m), min(H, y + h + m)
        face = bgr[y0:y1, x0:x1]
        if face.size == 0:
            return None
        rgb = cv2.cvtColor(cv2.resize(face, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = rgb - np.array([104, 117, 123], dtype=np.float32)
        inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
        name = sess.get_inputs()[0].name
        out = np.asarray(sess.run(None, {name: inp})[0]).reshape(-1)[:len(AGE_CLASSES)]
        total = float(out.sum())
        probs = out / total if total > 0 else np.ones(len(AGE_CLASSES)) / len(AGE_CLASSES)
        idx = int(probs.argmax())
        child_prob = float(probs[:CHILD_CLASSES].sum())
        is_child = idx < CHILD_CLASSES and child_prob >= CHILD_MIN_PROB
        print("[face] age guess: %s (child prob %.2f, weight %.2f)%s" % (
            AGE_CLASSES[idx], child_prob, weight, " -> child" if is_child else ""), flush=True)
        return {"label": AGE_CLASSES[idx], "child_prob": round(child_prob, 2), "is_child": is_child,
                "box": [int(x), int(y), int(w), int(h)], "weight": round(weight, 2)}
