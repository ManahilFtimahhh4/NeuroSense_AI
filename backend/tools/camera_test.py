import cv2

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise SystemExit("Could not open webcam. Check Windows camera permissions or close other camera apps.")
print("Webcam running. Press q in the camera window to quit.")
while True:
    ok, frame = camera.read()
    if not ok:
        print("Could not read webcam frame.")
        break
    cv2.imshow("NeuroSense webcam check - press q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
camera.release()
cv2.destroyAllWindows()
