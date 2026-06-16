import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import os

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/model.yml")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Employee ID to Name mapping
emp_map = {}
for folder in os.listdir("dataset"):
    parts = folder.split("_")
    emp_map[int(parts[0])] = parts[1]

# Attendance tracking
marked = {}

def mark_attendance(emp_id, emp_name, action):
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    file = "attendance.csv"
    if not os.path.exists(file):
        df = pd.DataFrame(columns=["ID","Name","Date","Time","Action"])
        df.to_csv(file, index=False)

    df = pd.read_csv(file)
    new_row = {"ID": emp_id, "Name": emp_name,
               "Date": date, "Time": time, "Action": action}
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(file, index=False)
    print(f"✅ {action} marked for {emp_name} at {time}")

cam = cv2.VideoCapture(0)
print("🎥 System running! Press E=Entry, X=Exit, Q=Quit")

while True:
    ret, frame = cam.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        id_, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        if confidence < 50:  # Good match
            name = emp_map.get(id_, "Unknown")
            label = f"{name} ({round(confidence)}%)"
            color = (0, 255, 0)
        else:
            name = "Unknown"
            label = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x,y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Press E for Entry, X for Exit
        key = cv2.waitKey(1) & 0xFF
        if key == ord('e') and name != "Unknown":
            mark_attendance(id_, name, "ENTRY")
        elif key == ord('x') and name != "Unknown":
            mark_attendance(id_, name, "EXIT")

    cv2.imshow("Face Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()