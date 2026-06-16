import cv2
import numpy as np
from PIL import Image
import os

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def get_training_data(data_folder):
    faces, ids = [], []
    for folder in os.listdir(data_folder):
        emp_id = int(folder.split("_")[0])
        folder_path = os.path.join(data_folder, folder)
        for img_file in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_file)
            img = Image.open(img_path).convert('L')
            img_array = np.array(img)
            faces.append(img_array)
            ids.append(emp_id)
    return faces, ids

print("🔄 Training model...")
faces, ids = get_training_data("dataset")
recognizer.train(faces, np.array(ids))

os.makedirs("trainer", exist_ok=True)
recognizer.save("trainer/model.yml")
print("✅ Model trained and saved!")