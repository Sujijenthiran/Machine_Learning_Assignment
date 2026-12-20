
import cv2

print("Searching for cameras...")

for index in range(5):

    print(f"\nTesting Camera Index: {index}")

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Cannot open")
        cap.release()
        continue

    print("Camera opened")

    while True:

        ret, frame = cap.read()

        if not ret:
            print("No frame received")
            break

        cv2.imshow(f"Camera Index {index}", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

cv2.destroyAllWindows()

print("Camera scanning completed")
