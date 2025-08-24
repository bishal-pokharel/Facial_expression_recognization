import pandas as pd
import numpy as np
import os
from PIL import Image
from tqdm import tqdm

# === CONFIG ===
csv_path = "fer2013new.csv"
output_base_dir = "images"  # will contain FER2013Train, FER2013Valid, FER2013Test

# === Load CSV ===
df = pd.read_csv(csv_path)

# === Folder map ===
usage_map = {
    "Training": "FER2013Train",
    "PublicTest": "FER2013Valid",
    "PrivateTest": "FER2013Test"
}

# === Create output folders ===
for folder in usage_map.values():
    os.makedirs(os.path.join(output_base_dir, folder), exist_ok=True)

# === Generate images ===
print("Generating images from fer2013new.csv...")
for i, row in tqdm(df.iterrows(), total=len(df)):
    pixels = row['Image name'].replace(".png", "")  # name is in Image name
    usage = row['Usage']
    target_folder = usage_map.get(usage)
    if not target_folder:
        continue

    image_name = row['Image name']
    # Construct the full path
    out_path = os.path.join(output_base_dir, target_folder, image_name)

    # Skip if image already exists
    if os.path.exists(out_path):
        continue

    # You will synthesize the image from the 'neutral'–'NF' columns
    # If your CSV doesn't have pixel values, image creation is NOT possible
    # So we use synthetic pixels here (grayscale noise for example)
    # ❗️But the original FER+ doesn't store pixels. You need the actual pixels to do it properly.
    # Instead, here’s a demo placeholder image (48x48 gray)

    # ❌ If your CSV does not contain pixel data, skip this st
