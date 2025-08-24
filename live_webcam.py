import cv2
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

# -------------------------------
# CONFIG
# -------------------------------
MODEL_PATH = "emotion_mnv2.keras"
LABELS_JSON = "labels.json"
CASCADE_PATH = "haarcascade_frontalface_default.xml"
IMG_SIZE = 224

# Load model + labels
model = load_model(MODEL_PATH)
with open(LABELS_JSON, "r") as f:
    idx_to_label = json.load(f)
idx_to_label = {int(k): v for k, v in idx_to_label.items()}

# Face detector
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Could not open webcam.")
    exit()

print("Press 'q' to quit.")

# For smoothing predictions
prediction_history = []
emotion_counts = {v: 0 for v in idx_to_label.values()}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60)
    )

    for (x, y, w, h) in faces:
        pad = int(0.15 * w)
        x1 = max(x - pad, 0); y1 = max(y - pad, 0)
        x2 = min(x + w + pad, frame.shape[1]); y2 = min(y + h + pad, frame.shape[0])
        face = frame[y1:y2, x1:x2]

        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE))
        arr = np.expand_dims(face_resized.astype("float32"), axis=0)
        arr = preprocess_input(arr)

        pred = model.predict(arr, verbose=0)[0]

        # Smoothing: keep last 3 predictions
        prediction_history.append(pred)
        if len(prediction_history) > 3:
            prediction_history.pop(0)
        smoothed_pred = np.mean(prediction_history, axis=0)
        cls_idx = int(np.argmax(smoothed_pred))
        cls_name = idx_to_label[cls_idx]
        conf = smoothed_pred[cls_idx]

        emotion_counts[cls_name] += 1

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{cls_name} ({conf:.2f})",
                    (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Display summary
    summary = ", ".join([f"{k}:{v}" for k, v in emotion_counts.items()])
    cv2.putText(frame, summary, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Facial Expression Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Final emotion counts:", emotion_counts)