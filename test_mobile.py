
import cv2

print("Connecting to Mobile DroidCam...")

cap = cv2.VideoCapture(1, cv2.CAP_MSMF)

if not cap.isOpened():
    print("ERROR: DroidCam cannot open")
    exit()

print("DroidCam opened successfully!")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Frame not received")
        break

    cv2.imshow("MOBILE DROIDCAM VIDEO", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
