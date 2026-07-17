import cv2

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    cv2.putText(frame,
                "Press S to test | Q to exit",
                (20,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2)

    cv2.imshow("Camera Test", frame)

    key = cv2.waitKey(100)

    if key == ord('s') or key == ord('S'):
        print("S key detected")

    if key == ord('q') or key == ord('Q'):
        break


cap.release()
cv2.destroyAllWindows()