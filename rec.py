import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime


# Load faces
path = "faces"

faces = []
names = []

for file in os.listdir(path):

    if file.endswith(".jpg"):

        img = cv2.imread(
            os.path.join(path, file),
            0
        )

        faces.append(img)

        name = os.path.splitext(file)[0]
        names.append(name)


print("Training completed")
print("Registered persons:", names)


# Face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

ids = np.arange(len(names))

recognizer.train(faces, ids)


# Face detector
face_detector = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)


# Attendance file
if not os.path.exists("attendance.csv"):

    df = pd.DataFrame(
        columns=[
            "Name",
            "Date",
            "Time",
            "Status"
        ]
    )

    df.to_csv(
        "attendance.csv",
        index=False
    )


marked = []


# Camera
cap = cv2.VideoCapture(0)


while True:

    ret, frame = cap.read()

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )


    detected_faces = face_detector.detectMultiScale(
        gray,
        1.3,
        5
    )


    for (x,y,w,h) in detected_faces:

        face = gray[y:y+h, x:x+w]


        id, confidence = recognizer.predict(face)


        if confidence < 80:

            name = names[id]

            status = "Present"


            # Mark attendance only once
            if name not in marked:

                now = datetime.now()

                date = now.strftime("%d-%m-%Y")
                time = now.strftime("%H:%M:%S")


                data = pd.DataFrame(
                    [[
                        name,
                        date,
                        time,
                        status
                    ]],
                    columns=[
                        "Name",
                        "Date",
                        "Time",
                        "Status"
                    ]
                )


                data.to_csv(
                    "attendance.csv",
                    mode="a",
                    header=False,
                    index=False
                )


                marked.append(name)

                print(name, "marked Present")


            display = name + " - Present"


        else:

            display = "Unknown"


        cv2.rectangle(
            frame,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
        )


        cv2.putText(
            frame,
            display,
            (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )


    cv2.imshow(
        "AI Attendance System",
        frame
    )


    key = cv2.waitKey(1)

    if key == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()