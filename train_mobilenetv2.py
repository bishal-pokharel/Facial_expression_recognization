import os, json, math
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# ------------ CONFIG ------------
DATA_DIR_TRAIN = "images/train"
DATA_DIR_VAL   = "images/test"
IMG_SIZE = 160            # MobileNetV2 works great with 160 or 224
BATCH    = 64
EPOCHS_TOP = 12            # first stage: train top only
EPOCHS_FINE = 30          # second stage: fine-tune last layers
LR_BASE = 1e-3
LR_FINE = 1e-4
NUM_CLASSES = 7           # angry, disgust, fear, happy, sad, surprise, neutral
MODEL_OUT = "emotion_mnv2.keras"
LABELS_JSON = "labels.json"
# --------------------------------

# MobileNetV2 preprocessing (expects RGB [-1,1] after preprocessing)
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

# Data augmentation (light but effective)
train_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.2,
    brightness_range=[0.7, 1.3],
    shear_range=0.15,
    horizontal_flip=True
)
val_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_ds = train_gen.flow_from_directory(
    DATA_DIR_TRAIN,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",              # MobileNetV2 expects 3 channels
    batch_size=BATCH,
    class_mode="categorical",
    shuffle=True
)
val_ds = val_gen.flow_from_directory(
    DATA_DIR_VAL,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH,
    class_mode="categorical",
    shuffle=False
)

# Save index->label mapping so inference uses the same order
idx_to_label = {v:k for k,v in train_ds.class_indices.items()}
with open(LABELS_JSON, "w") as f:
    json.dump(idx_to_label, f, indent=2)
print("Saved label map to", LABELS_JSON, idx_to_label)

# --- Build model: base frozen ---
base = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3),
                   include_top=False, weights="imagenet")
base.trainable = False

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
model = models.Model(inputs, outputs)

model.compile(optimizer=tf.keras.optimizers.Adam(LR_BASE),
              loss="categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

callbacks = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ModelCheckpoint("best_top.keras", monitor="val_loss",
                    save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1)
]

history_top = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_TOP,
    callbacks=callbacks
)

# --- Fine-tune last blocks of MobileNetV2 ---
# Unfreeze last ~30 layers (keeps BN layers in inference mode)
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(LR_FINE),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

callbacks_ft = [
    EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
    ModelCheckpoint("best_finetune.keras", monitor="val_loss",
                    save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1)
]

history_ft = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FINE,
    callbacks=callbacks_ft
)

model.save(MODEL_OUT)
print("✅ Saved:", MODEL_OUT)
