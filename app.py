
from flask import Flask, render_template, request, Response, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from model.mobilenetv2_preprocessing import preprocess_rgb_image
from werkzeug.utils import secure_filename
import numpy as np
import json
import os
import cv2
import threading
import atexit
import queue
import time

app = Flask(__name__)

# Load AI model
MODEL_PATH = "model/mobilenetv2_candidate_v2_updated.keras"
model = load_model(MODEL_PATH)

# Load class names
with open("model/class_names.json", "r") as f:
    class_names = json.load(f)

# Upload folder
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Camera configuration
DROIDCAM_INDEX = 1
DROIDCAM_BACKEND = cv2.CAP_MSMF
CAMERA_WIDTH = 480
CAMERA_HEIGHT = 360
PREDICTION_INTERVAL = 5
JPEG_QUALITY = 70
WRENCH_THRESHOLD = 0.65
MODEL_HEIGHT, MODEL_WIDTH = model.input_shape[1:3]
if (MODEL_HEIGHT, MODEL_WIDTH) != (224, 224):
    raise ValueError(
        f"Unexpected model input shape: {model.input_shape}; "
        "expected 224x224x3"
    )
camera = None
camera_lock = threading.Lock()
stream_lock = threading.Lock()
model_lock = threading.Lock()
prediction_state_lock = threading.Lock()
latest_prediction = "Detecting..."
latest_confidence = 0.0
latest_preprocessing_ms = 0.0
latest_inference_ms = 0.0
prediction_queue = queue.Queue(maxsize=1)
prediction_worker_stop = threading.Event()
with model_lock:
    model(np.zeros((1, 224, 224, 3), dtype=np.float32), training=False).numpy()


def verify_droidcam_device():
    """Confirm Index 1 is still a DroidCam device without opening a camera."""

    try:
        from pygrabber.dshow_graph import FilterGraph

        devices = FilterGraph().get_input_devices()
    except Exception as error:
        return None, (
            "Could not verify camera device names. Ensure pygrabber is "
            f"available and try again. Details: {error}"
        )

    if DROIDCAM_INDEX >= len(devices):
        return None, (
            "DroidCam was not found at camera index 1. Run "
            "list_cameras.py to check the current device list."
        )

    device_name = devices[DROIDCAM_INDEX]
    if "droidcam" not in device_name.casefold():
        return None, (
            f"Camera index 1 is {device_name!r}, not DroidCam. "
            "No camera was opened. Run list_cameras.py to check the "
            "current device list."
        )

    return device_name, None


def predict_image(img_array):
    with model_lock:
        result = float(model(img_array, training=False).numpy()[0][0])

    predicted_index = int(result >= WRENCH_THRESHOLD)
    prediction = class_names[predicted_index]

    confidence = float(
        result if predicted_index == 1 else 1 - result
    ) * 100

    return prediction, confidence


def format_live_prediction(prediction):
    if prediction == class_names[0]:
        return "NO DOUBLE OPEN-END WRENCH", (0, 0, 255)
    if prediction == class_names[1]:
        return "DOUBLE OPEN-END WRENCH", (0, 255, 0)
    return "Detecting...", (0, 255, 255)


def prediction_worker():
    global latest_prediction, latest_confidence
    global latest_preprocessing_ms, latest_inference_ms

    while not prediction_worker_stop.is_set():
        try:
            frame = prediction_queue.get(timeout=0.25)
        except queue.Empty:
            continue

        if frame is None:
            continue

        preprocessing_started = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        processed = preprocess_rgb_image(rgb)
        img_array = np.expand_dims(processed.numpy(), axis=0)
        latest_preprocessing_ms = (
            time.perf_counter() - preprocessing_started
        ) * 1000

        inference_started = time.perf_counter()
        prediction, confidence = predict_image(img_array)
        latest_inference_ms = (
            time.perf_counter() - inference_started
        ) * 1000

        with prediction_state_lock:
            latest_prediction = prediction
            latest_confidence = confidence


prediction_worker_thread = threading.Thread(
    target=prediction_worker,
    name="wrench-prediction-worker",
    daemon=True
)
prediction_worker_thread.start()


@app.route("/prediction_status")
def prediction_status():

    with prediction_state_lock:
        prediction = latest_prediction
        confidence = latest_confidence
        preprocessing_ms = latest_preprocessing_ms
        inference_ms = latest_inference_ms

    display_prediction, _ = format_live_prediction(prediction)
    return jsonify({
        "prediction": display_prediction,
        "confidence": confidence,
        "preprocessing_ms": preprocessing_ms,
        "inference_ms": inference_ms,
        "ready": prediction != "Detecting..."
    })


# Dashboard
@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    confidence = None

    if request.method == "POST":

        file = request.files.get("file")

        if file and file.filename:

            filename = secure_filename(file.filename)
            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"], filename
            )

            file.save(filepath)

            img = image.load_img(filepath)
            img_array = np.asarray(image.img_to_array(img), dtype=np.uint8)
            processed = preprocess_rgb_image(img_array)
            img_array = np.expand_dims(processed.numpy(), axis=0)

            prediction, confidence = predict_image(img_array)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence
    )


# Start DroidCam
@app.route("/start_camera", methods=["POST"])
def start_camera():

    global camera
    global latest_prediction, latest_confidence

    with camera_lock:

        if camera is not None:
            if camera.isOpened():
                return jsonify({"status": "Camera already running"})
            camera.release()
            camera = None

        print("Connecting to camera...")

        with prediction_state_lock:
            latest_prediction = "Detecting..."
            latest_confidence = 0.0

        device_name, device_error = verify_droidcam_device()
        if device_error:
            return jsonify({
                "status": "error",
                "message": device_error
            }), 503

        camera = cv2.VideoCapture(DROIDCAM_INDEX, DROIDCAM_BACKEND)

        if not camera.isOpened():

            camera.release()
            camera = None

            return jsonify({
                "status": "error",
                "message": (
                    f"{device_name} was detected at camera index 1, but "
                    "OpenCV could not open it with CAP_MSMF. Confirm the "
                    "DroidCam Client is running and close other apps using "
                    "DroidCam. No other camera or index was tried."
                )
            }), 503

        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

        # Verify first frame
        success, frame = camera.read()

        if not success or frame is None:

            camera.release()
            camera = None

            return jsonify({
                "status": "error",
                "message": (
                    f"{device_name} opened but sent no video frame. Confirm "
                    "the phone camera is connected and streaming in the "
                    "DroidCam Client."
                )
            }), 503

        print("DroidCam connected successfully")
        print("Frame size:", frame.shape)

    return jsonify({"status": "Camera started"})


# Stop camera
def release_camera():

    global camera

    with camera_lock:

        if camera is not None:
            camera.release()
            camera = None


atexit.register(release_camera)


@app.route("/stop_camera", methods=["POST"])
def stop_camera():

    release_camera()

    print("Camera stopped")

    return jsonify({"status": "Camera stopped"})


# Generate live video frames
def predict_camera_frame(frame):
    try:
        prediction_queue.put(frame, block=False)
    except queue.Full:
        try:
            prediction_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            prediction_queue.put(frame, block=False)
        except queue.Full:
            pass


def generate_frames():

    global camera

    frame_count = 0

    while True:

        with camera_lock:

            if camera is None or not camera.isOpened():
                break

            success, frame = camera.read()

        if not success or frame is None:
            print("Frame reading failed")
            break

        frame_count += 1

        # AI prediction every 5 frames
        if frame_count % PREDICTION_INTERVAL == 0:
            predict_camera_frame(frame.copy())

        with prediction_state_lock:
            prediction = latest_prediction
            confidence = latest_confidence

        display_prediction, text_color = format_live_prediction(prediction)
        text = (
            f"{display_prediction}: {confidence:.2f}%"
            if prediction != "Detecting..."
            else display_prediction
        )

        cv2.putText(
            frame,
            text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            text_color,
            2
        )

        # Encode video frame
        ret, buffer = cv2.imencode(
            ".jpg", frame,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )

        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes + b"\r\n"
        )


# Video streaming route
@app.route("/video_feed")
def video_feed():

    if not stream_lock.acquire(blocking=False):
        return "Camera stream is already active", 409

    with camera_lock:

        if camera is None or not camera.isOpened():
            stream_lock.release()
            return "Camera is not running", 503

    response = Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )
    response.call_on_close(stream_lock.release)
    return response


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True,
        use_reloader=False
    )
