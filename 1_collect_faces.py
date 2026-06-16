import cv2
import os

# Enter employee name and ID
emp_id = input("Enter Employee ID: ")
emp_name = input("Enter Employee Name: ")

# Create folder
path = f"dataset/{emp_id}_{emp_name}"
os.makedirs(path, exist_ok=True)

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cam = cv2.VideoCapture(0)
count = 0

print("📸 Camera started! Looking at camera...")

while True:
    ret, frame = cam.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        # Save face image
        cv2.imwrite(f"{path}/img_{count}.jpg", gray[y:y+h, x:x+w])
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, f"Captured: {count}/100", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Collecting Faces - Press Q to quit", frame)

    if count >= 100 or cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
print(f"✅ Done! {count} images saved for {emp_name}")