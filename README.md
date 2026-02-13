# Smart Face Recognition System

Live webcam face recognition that learns new faces automatically.

---

## Requirements

Make sure you have Python installed, then install the dependencies:

```
pip install opencv-python opencv-contrib-python numpy Pillow
```

---

## How to run

```
python face_recognition_app.py
```

That's it. A window will open showing your webcam feed.

---

## Controls

| Key | What it does |
|-----|--------------|
| Q   | Quit the program |
| R   | Force retrain the model right now |

---

## How to add a known person

1. Create a folder inside `known_faces/` named after the person
2. Drop their JPEG or PNG photos inside it
3. Run the program — it trains automatically on startup

Example layout:
```
known_faces/
  Alice/
    photo1.jpg
    photo2.jpg
  Bob/
    headshot.png
```

You can also use the helper script:
```
python add_person.py --add "Alice" --photos alice1.jpg alice2.jpg
```

---

## What happens when an unknown face appears

1. A red box appears around the face with a capture counter
2. The program automatically takes a photo every 2 seconds
3. After 10 photos it retrains itself
4. That face is now remembered as `Unknown_1`, `Unknown_2`, etc.

To give an unknown person a real name after they have been captured:
```
python add_person.py --promote Unknown_1 "Charlie"
```
This moves their photos into `known_faces/Charlie/` and retrains.

---

## Helper script commands

```
# See everyone the system currently knows
python add_person.py --list

# Add a new person with photos
python add_person.py --add "Diana" --photos d1.jpg d2.jpg

# Remove someone
python add_person.py --remove "Bob"

# Give a captured unknown a real name
python add_person.py --promote Unknown_2 "Eve"

# Force retrain without opening the camera
python add_person.py --retrain
```

---

## Tips for better accuracy

- Use 5 to 10 photos per person
- Include slight variations in angle and lighting
- iPhone selfies work great — just convert HEIC to JPEG first
  - On iPhone: Settings > Camera > Formats > Most Compatible
- If a known person keeps showing as Unknown, open `face_recognition_app.py`
  and lower `UNKNOWN_THRESHOLD` from 80 to around 65
- If strangers are being matched to someone, raise it to around 90

---

## Folder structure

```
face_recognition_app.py   <- main program
add_person.py             <- helper for managing people
known_faces/              <- your photos go here
training_data/            <- auto-filled by the program
face_model.yml            <- saved after first training
face_labels.pkl           <- saved label map
```
