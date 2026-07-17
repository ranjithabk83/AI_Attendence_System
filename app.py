import cv2
import os

if not os.path.exists("faces"):
    os.makedirs("faces")

face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)
cap = cv2.VideoCapture(0)

name = input("Enter name: ")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera error")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        1.3,
        5
    )

    face_img = None

    for (x,y,w,h) in faces:

        cv2.rectangle(
            frame,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
        )

        face_img = frame[y:y+h, x:x+w]


    cv2.putText(
        frame,
        "S = Save | Q = Exit",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )


    cv2.imshow("Face Capture", frame)


    key = cv2.waitKey(1) & 0xFF


    if key == ord('s'):

        if face_img is not None:

            path = "faces/" + name + ".jpg"

            cv2.imwrite(path, face_img)

            print("Saved:", path)

            name = input("Enter next name: ")

        else:
            print("No face detected")


    if key == ord('q'):

        break


cap.release()
cv2.destroyAllWindows()