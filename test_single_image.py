from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import numpy as np

# Load model
model = load_model("emotion_model.h5")

# Load and preprocess image
img_path = r"C:\FERPlus\images\train\angry\Training_556531.jpg"  # Use your own image path
img = image.load_img(img_path, target_size=(48, 48), color_mode="grayscale")
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0

# Predict
pred = model.predict(img_array)
classes = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
print("Prediction:", classes[np.argmax(pred)])
