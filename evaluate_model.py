# evaluate_model.py
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Rescaling, GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import os
import tensorflow as tf

# -------------------------------
# CONFIG
# -------------------------------
MODEL_PATH = "emotion_effnetb0_final.keras"
TEST_DIR = "images/test"
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 7

# -------------------------------
# 1. BUILD MODEL (Exact Match)
# -------------------------------
print("🧱 Building model with exact architecture...")

inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = Rescaling(1.0 / 255.0)(inputs)

base = EfficientNetB0(
    include_top=False,
    weights=None,
    input_tensor=x
)
base.trainable = True

x = base.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
outputs = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs, outputs)
print(f"✅ Model built with {model.count_params():,} params.")

# -------------------------------
# 2. LOAD WEIGHTS (From Final .keras)
# -------------------------------
print("📥 Loading weights...")
model.load_weights(MODEL_PATH)
print("✅ Weights loaded by position.")

# -------------------------------
# 3. COMPILE
# -------------------------------
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy', 'top_k_categorical_accuracy']
)
print("✅ Model compiled.")

# -------------------------------
# 4. DATA GENERATOR
# -------------------------------
print("📁 Loading test data...")
test_gen = ImageDataGenerator()
test_ds = test_gen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# -------------------------------
# 5. EVALUATE
# -------------------------------
print("📊 Evaluating...")
results = model.evaluate(test_ds, verbose=1)
test_loss = results[0]
test_acc = results[1]
top2_acc = results[2]

print(f"\n✅ Top-1 Accuracy: {test_acc * 100:.2f}%")
print(f"✅ Top-2 Accuracy: {top2_acc * 100:.2f}%")

# -------------------------------
# 6. PREDICTIONS & REPORT
# -------------------------------
y_pred = model.predict(test_ds, verbose=1)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = test_ds.classes
labels = list(test_ds.class_indices.keys())

print("\n📋 Classification Report:")
print(classification_report(y_true, y_pred_classes, target_names=labels))

# -------------------------------
# 7. CONFUSION MATRIX
# -------------------------------
cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(9, 8))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(len(labels))
plt.xticks(tick_marks, labels, rotation=45)
plt.yticks(tick_marks, labels)
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
plt.tight_layout()
plt.show()

# -------------------------------
# 8. SAVE REPORT
# -------------------------------
with open("evaluation_report.txt", "w") as f:
    f.write(f"Top-1 Accuracy: {test_acc * 100:.2f}%\n")
    f.write(f"Top-2 Accuracy: {top2_acc * 100:.2f}%\n\n")
    f.write(classification_report(y_true, y_pred_classes, target_names=labels))
print("✅ Evaluation report saved.")