
import cv2
import time

print("DroidCam Camera Detection")

for index in range(5):

    print(f"\nChecking Index {index}")

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Camera unavailable")
        cap.release()
        continue

    time.sleep(2)

    ret, frame = cap.read()

    if ret and frame is not None:

        print("Frame received")
        print("Brightness:", frame.mean())
        print("Variation:", frame.std())

        cv2.imshow(f"Camera Index {index}", frame)

        print("Press Q to continue")

        while True:

            ret, frame = cap.read()

            if ret and frame is not None:
                cv2.imshow(f"Camera Index {index}", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    else:
        print("No frame")

    cap.release()
    cv2.destroyAllWindows()

print("Testing completed")
