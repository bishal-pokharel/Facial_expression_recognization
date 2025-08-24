# import cv2
# print(cv2.data.haarcascades)

import zipfile

MODEL_PATH = "emotion_effnetb0.keras"

print("📦 Inspecting .keras file contents...")
try:
    with zipfile.ZipFile(MODEL_PATH, 'r') as z:
        files = z.namelist()
        print("✅ Files found in archive:")
        for f in files:
            print(f"  - {f}")
except zipfile.BadZipFile:
    print("❌ Not a valid ZIP file. It might be an HDF5 (.h5) file misnamed as .keras")