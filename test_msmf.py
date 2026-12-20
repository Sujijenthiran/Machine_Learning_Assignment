
import cv2

for index in range(6):

    print(f"\nTesting camera {index} using MSMF")

    cap = cv2.VideoCapture(index, cv2.CAP_MSMF)

    if not cap.isOpened():
        print("Cannot open")
        cap.release()
        continue

    print("Camera opened successfully")

    ret, frame = cap.read()

    if ret:
        print("Video frame received:", frame.shape)

        cv2.imshow(f"Camera Index {index}", frame)
        cv2.waitKey(0)
    else:
        print("No video received")

    cap.release()
    cv2.destroyAllWindows()

print("\nTesting completed")
