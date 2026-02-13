"""
add_person.py  –  Helper to add a new person to known_faces/
=================================================================
Usage examples:
  python add_person.py --name "Alice"  --photos /path/to/alices/photos
  python add_person.py --name "Bob"    --photos bob1.jpg bob2.png
  python add_person.py --list                       (show who is known)
  python add_person.py --remove "Bob"               (remove a person)
  python add_person.py --retrain                    (force retrain only)
"""

import argparse
import os
import sys
import shutil
import pickle
import cv2
import numpy as np
from pathlib import Path

KNOWN_FACES_DIR   = "known_faces"
TRAINING_DATA_DIR = "training_data"
MODEL_PATH        = "face_model.yml"
LABELS_PATH       = "face_labels.pkl"

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)


def load_images_from_dir(base_dir):
    images, labels, label_map = [], [], {}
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
            gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
            if len(faces) == 0:
                face_roi = cv2.resize(gray, (200, 200))
            else:
                x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
                face_roi   = cv2.resize(gray[y:y+h, x:x+w], (200, 200))

            images.append(face_roi)
            labels.append(label)

    return images, labels, label_map


def retrain():
    print("[INFO] Retraining …")
    images, labels, label_map = load_images_from_dir(KNOWN_FACES_DIR)

    imgs2, lbls2, lmap2 = load_images_from_dir(TRAINING_DATA_DIR)
    if imgs2:
        offset = max(label_map.keys(), default=-1) + 1
        for k, v in lmap2.items():
            label_map[offset + k] = v
        images += imgs2
        labels += [l + offset for l in lbls2]

    if not images:
        print("[WARN] No training data found.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, np.array(labels))
    recognizer.save(MODEL_PATH)
    with open(LABELS_PATH, "wb") as f:
        pickle.dump(label_map, f)
    print(f"[OK] Trained on {len(images)} images, "
          f"people: {list(label_map.values())}")


def list_people():
    known = sorted(p.name for p in Path(KNOWN_FACES_DIR).iterdir()
                   if p.is_dir()) if Path(KNOWN_FACES_DIR).exists() else []
    captured = sorted(p.name for p in Path(TRAINING_DATA_DIR).iterdir()
                      if p.is_dir()) if Path(TRAINING_DATA_DIR).exists() else []

    print("─" * 40)
    print("  Known faces (known_faces/):")
    for n in known:
        count = len(list(Path(KNOWN_FACES_DIR, n).glob("*.*")))
        print(f"    • {n}  ({count} photos)")
    if not known:
        print("    (none)")

    print("\n  Auto-captured unknowns (training_data/):")
    for n in captured:
        count = len(list(Path(TRAINING_DATA_DIR, n).glob("*.*")))
        print(f"    • {n}  ({count} captures)")
    if not captured:
        print("    (none)")
    print("─" * 40)


def add_person(name, photo_paths):
    dest = Path(KNOWN_FACES_DIR) / name
    dest.mkdir(parents=True, exist_ok=True)

    copied = 0
    for src in photo_paths:
        src_path = Path(src)
        if not src_path.exists():
            print(f"[WARN] File not found: {src}")
            continue
        if src_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            print(f"[WARN] Skipping unsupported format: {src_path.name}")
            continue
        dst_path = dest / src_path.name
        # Avoid name collision
        counter = 0
        while dst_path.exists():
            counter += 1
            dst_path = dest / f"{src_path.stem}_{counter}{src_path.suffix}"
        shutil.copy2(src_path, dst_path)
        copied += 1
        print(f"  Copied: {src_path.name} → {dst_path}")

    print(f"[OK] Added {copied} photo(s) for '{name}'.")


def promote_unknown(unknown_name, real_name):
    """Rename an auto-captured unknown to a real name and move to known_faces."""
    src = Path(TRAINING_DATA_DIR) / unknown_name
    if not src.exists():
        print(f"[ERR] '{unknown_name}' not found in training_data/")
        return

    dst = Path(KNOWN_FACES_DIR) / real_name
    dst.mkdir(parents=True, exist_ok=True)

    for img in src.glob("*.*"):
        shutil.copy2(img, dst / img.name)

    shutil.rmtree(src)
    print(f"[OK] Promoted '{unknown_name}' → '{real_name}' in known_faces/")


def remove_person(name):
    removed = False
    for base in (KNOWN_FACES_DIR, TRAINING_DATA_DIR):
        p = Path(base) / name
        if p.exists():
            shutil.rmtree(p)
            print(f"[OK] Removed '{name}' from {base}/")
            removed = True
    if not removed:
        print(f"[WARN] '{name}' not found in known_faces/ or training_data/")


def main():
    parser = argparse.ArgumentParser(
        description="Manage known faces for the face recognition system.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--add",    metavar="NAME",
                       help="Add a new person (use with --photos)")
    group.add_argument("--remove", metavar="NAME",
                       help="Remove a person from the dataset")
    group.add_argument("--promote",nargs=2,
                       metavar=("UNKNOWN_NAME", "REAL_NAME"),
                       help="Rename an auto-captured unknown to a real name")
    group.add_argument("--list",   action="store_true",
                       help="List all known people")
    group.add_argument("--retrain",action="store_true",
                       help="Force retrain the model")

    parser.add_argument("--photos", nargs="+", metavar="FILE",
                        help="Photo files to add (used with --add)")

    args = parser.parse_args()

    os.makedirs(KNOWN_FACES_DIR,   exist_ok=True)
    os.makedirs(TRAINING_DATA_DIR, exist_ok=True)

    if args.list:
        list_people()

    elif args.add:
        if not args.photos:
            parser.error("--add requires --photos")
        add_person(args.add, args.photos)
        retrain()

    elif args.remove:
        remove_person(args.remove)
        retrain()

    elif args.promote:
        promote_unknown(args.promote[0], args.promote[1])
        retrain()

    elif args.retrain:
        retrain()


if __name__ == "__main__":
    main()
