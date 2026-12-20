
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from pathlib import Path
from mobilenetv2_preprocessing import preprocess_rgb_image

MODEL_PATH = "model/mobilenetv2_candidate_v2_updated.keras"

model = tf.keras.models.load_model(MODEL_PATH)
IMG_SIZE = model.input_shape[1:3]

class_names = ["negative", "with wrench"]

img_path = input("Enter image path: ")

img = image.load_img(img_path)
img_array = np.asarray(image.img_to_array(img), dtype=np.uint8)
img_array = np.expand_dims(preprocess_rgb_image(img_array).numpy(), axis=0)

prediction = float(model(img_array, training=False).numpy()[0][0])

if prediction >= 0.65:
    print("Prediction: DOUBLE OPEN-END WRENCH")
    print(f"Confidence: {prediction * 100:.2f}%")
else:
    print("Prediction: NO DOUBLE OPEN-END WRENCH")
    print(f"Confidence: {(1-prediction) * 100:.2f}%")
