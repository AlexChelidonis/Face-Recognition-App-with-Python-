"""
Smart Face Recognition System
==============================
Features:
  - Load known faces from jpeg/png photos (by folder name = person name)
  - Match live webcam faces against known faces
  - Display name + confidence below each face rectangle
  - Detect unknown faces, auto-capture training images, retrain on-the-fly
  - Persists trained data so recognised faces survive restarts

Dependencies:
  pip install opencv-python opencv-contrib-python numpy Pillow
"""

import cv2
import os
import numpy as np
import pickle
import time
import sys
from pathlib import Path


# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────
KNOWN_FACES_DIR   = "known_faces"        # sub-folders named after each person
TRAINING_DATA_DIR = "training_data"      # where new unknown captures are stored
MODEL_PATH        = "face_model.yml"     # persisted LBPH model
LABELS_PATH       = "face_labels.pkl"    # persisted label <-> name mapping

CAPTURE_INTERVAL      = 2.0    # seconds between auto-captures of an unknown face
CAPTURES_PER_UNKNOWN  = 10     # how many photos to grab before retraining
UNKNOWN_THRESHOLD     = 80     # LBPH distance: above this = "Unknown"
RECT_COLOR_KNOWN      = (0, 220, 100)   # green
RECT_COLOR_UNKNOWN    = (0, 80, 255)    # red-orange
FONT                  = cv2.FONT_HERSHEY_DUPLEX


# ─────────────────────────────────────────────
#  Haar cascade detector
# ─────────────────────────────────────────────
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
if face_cascade.empty():
    sys.exit("[ERROR] Could not load Haar cascade. Check your OpenCV install.")


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
def ensure_dirs():
    os.makedirs(KNOWN_FACES_DIR,   exist_ok=True)
    os.makedirs(TRAINING_DATA_DIR, exist_ok=True)


def load_images_from_dir(base_dir):
    """
    Walks base_dir.  Each immediate sub-folder is a person's name.
    Returns (images_gray_list, labels_int_list, label_to_name_dict).
    """
    images, labels = [], []
    label_map = {}          # int -> name
    label_counter = 0

    base = Path(base_dir)
    if not base.exists():
        return images, labels, label_map

    for person_dir in sorted(base.iterdir()):
        if not person_dir.is_dir():
            continue
        name  = person_dir.name
        label = label_counter
        label_map[label] = name
        label_counter += 1

        for img_path in person_dir.glob("*"):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # Detect face in the photo and crop it
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1,
                                                  minNeighbors=5, minSize=(60, 60))
            if len(faces) == 0:
                # No face found – use full image resized
                face_roi = cv2.resize(gray, (200, 200))
            else:
                x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
                face_roi = cv2.resize(gray[y:y+h, x:x+w], (200, 200))

            images.append(face_roi)
            labels.append(label)

    return images, labels, label_map


def train_model(extra_base_dir=None):
    """
    Trains LBPH on known_faces/ and (optionally) training_data/.
    Saves model + label map to disk.
    Returns (recognizer, label_map) or (None, {}) if no data.
    """
    print("[INFO] Training model …")
    images, labels, label_map = load_images_from_dir(KNOWN_FACES_DIR)

    if extra_base_dir:
        imgs2, lbls2, lmap2 = load_images_from_dir(extra_base_dir)
        # Merge label maps – avoid collisions
        offset = max(label_map.keys(), default=-1) + 1
        for k, v in lmap2.items():
            label_map[offset + k] = v
        images += imgs2
        labels += [l + offset for l in lbls2]

    if not images:
        print("[WARN] No training images found. "
              f"Add sub-folders with photos to '{KNOWN_FACES_DIR}/'.")
        return None, {}

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, np.array(labels))
    recognizer.save(MODEL_PATH)
    with open(LABELS_PATH, "wb") as f:
        pickle.dump(label_map, f)

    names = list(label_map.values())
    print(f"[INFO] Model trained on {len(images)} images, "
          f"{len(names)} people: {names}")
    return recognizer, label_map


def load_model():
    """Load a previously saved model, or return None."""
    if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(MODEL_PATH)
        with open(LABELS_PATH, "rb") as f:
            label_map = pickle.load(f)
        print(f"[INFO] Loaded saved model – knows: {list(label_map.values())}")
        return recognizer, label_map
    return None, {}


def draw_label(frame, text, x, y, w, h, color, confidence=None):
    """Draw rectangle + name + confidence bar."""
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

    # Background pill for text
    label  = text if confidence is None else f"{text}  {confidence:.0f}%"
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 1)
    pad = 4
    cv2.rectangle(frame,
                  (x - 1, y + h),
                  (x + tw + pad * 2, y + h + th + pad * 2),
                  color, cv2.FILLED)
    cv2.putText(frame, label,
                (x + pad, y + h + th + pad),
                FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
#  Unknown-face tracker
# ─────────────────────────────────────────────
class UnknownTracker:
    """
    Tracks a single unknown face ROI position over time.
    When CAPTURES_PER_UNKNOWN frames have been saved it triggers retraining.
    """
    def __init__(self, name_hint):
        self.name         = name_hint          # e.g. "Unknown_1"
        self.capture_dir  = os.path.join(TRAINING_DATA_DIR, name_hint)
        os.makedirs(self.capture_dir, exist_ok=True)
        self.count        = 0
        self.last_capture = 0.0
        self.done         = False              # True once enough frames captured

    def try_capture(self, gray_roi):
        now = time.time()
        if self.done:
            return False
        if now - self.last_capture < CAPTURE_INTERVAL:
            return False

        path = os.path.join(self.capture_dir,
                            f"cap_{self.count:04d}.jpg")
        resized = cv2.resize(gray_roi, (200, 200))
        cv2.imwrite(path, resized)
        self.count       += 1
        self.last_capture = now
        remaining = CAPTURES_PER_UNKNOWN - self.count
        print(f"[CAPTURE] {self.name}: {self.count}/{CAPTURES_PER_UNKNOWN} "
              f"({'done – retraining soon' if remaining == 0 else f'{remaining} more needed'})")

        if self.count >= CAPTURES_PER_UNKNOWN:
            self.done = True
            return True          # signal: ready to retrain
        return False

    def progress_text(self):
        return (f"Capturing… {self.count}/{CAPTURES_PER_UNKNOWN}"
                if not self.done else "Retraining…")


# ─────────────────────────────────────────────
#  Main application
# ─────────────────────────────────────────────
def main():
    ensure_dirs()

    print("=" * 56)
    print("  Smart Face Recognition System")
    print("=" * 56)
    print(f"  Known faces dir : {os.path.abspath(KNOWN_FACES_DIR)}/")
    print(f"  Training data   : {os.path.abspath(TRAINING_DATA_DIR)}/")
    print(f"  Unknown threshold (LBPH distance): {UNKNOWN_THRESHOLD}")
    print("=" * 56)
    print()

    # ── load or train ──────────────────────────────────────────
    recognizer, label_map = load_model()
    if recognizer is None:
        recognizer, label_map = train_model(extra_base_dir=TRAINING_DATA_DIR)

    # ── open webcam ────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("[ERROR] Cannot open webcam.")

    print("[INFO] Running. Press  Q  to quit,  R  to force retrain.")
    print()

    unknown_id_counter = 0
    unknown_trackers   = {}   # face_position_key -> UnknownTracker
    retrain_requested  = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray  = cv2.equalizeHist(gray)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5,
            minSize=(80, 80), flags=cv2.CASCADE_SCALE_IMAGE
        )

        # Keep track of which tracker keys were seen this frame
        seen_keys = set()

        for (x, y, w, h) in faces:
            roi = cv2.resize(gray[y:y+h, x:x+w], (200, 200))

            if recognizer is not None and label_map:
                label_id, distance = recognizer.predict(roi)
                confidence_pct     = max(0.0, 100 - distance)  # invert for display
                is_known           = distance < UNKNOWN_THRESHOLD

                if is_known:
                    name  = label_map.get(label_id, "Unknown")
                    color = RECT_COLOR_KNOWN
                    draw_label(frame, name, x, y, w, h, color, confidence_pct)

                else:
                    # ── Unknown face ─────────────────────────────
                    # Use rounded centre as position key
                    cx = round((x + w // 2) / 50) * 50
                    cy = round((y + h // 2) / 50) * 50
                    key = (cx, cy)
                    seen_keys.add(key)

                    if key not in unknown_trackers:
                        unknown_id_counter += 1
                        uname = f"Unknown_{unknown_id_counter}"
                        unknown_trackers[key] = UnknownTracker(uname)
                        print(f"[DETECT] New unknown face → {uname}")

                    tracker = unknown_trackers[key]
                    ready   = tracker.try_capture(roi)

                    if ready or retrain_requested:
                        retrain_requested = False
                        # Retrain with both known_faces and training_data
                        recognizer, label_map = train_model(
                            extra_base_dir=TRAINING_DATA_DIR)
                        # Remove trackers whose person is now known
                        known_names = set(label_map.values())
                        unknown_trackers = {
                            k: t for k, t in unknown_trackers.items()
                            if t.name not in known_names
                        }

                    color   = RECT_COLOR_UNKNOWN
                    overlay = tracker.progress_text()
                    draw_label(frame, overlay, x, y, w, h, color)

            else:
                # No model yet – show plain rectangle
                draw_label(frame, "No model", x, y, w, h, (200, 200, 0))

        # Clean up stale trackers (face left frame)
        stale = [k for k in unknown_trackers if k not in seen_keys]
        for k in stale:
            del unknown_trackers[k]

        # ── HUD overlay ────────────────────────────────────────
        known_count   = len(label_map)
        unknown_count = len(unknown_trackers)
        hud = (f"Known: {known_count}  |  "
               f"Tracking unknown: {unknown_count}  |  "
               f"Q=quit  R=retrain")
        cv2.putText(frame, hud, (10, frame.shape[0] - 10),
                    FONT, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow("Smart Face Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            print("[INFO] Manual retrain requested …")
            retrain_requested = True

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Exited cleanly.")


if __name__ == "__main__":
    main()
