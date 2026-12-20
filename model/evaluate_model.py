
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Load configuration
DATASET_DIR = Path("dataset")
MODEL_PATH = "model/saved_model.keras"

BATCH_SIZE = 32
SEED = 42

with open("model/class_names.json", "r") as f:
    CLASS_NAMES = json.load(f)

# Use the loaded model's input dimensions for evaluation preprocessing.
model = tf.keras.models.load_model(MODEL_PATH)
IMG_SIZE = tuple(int(size) for size in model.input_shape[1:3])

# 2. Collect dataset
image_paths = []
labels = []

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

for label, class_name in enumerate(CLASS_NAMES):

    folder = DATASET_DIR / class_name

    files = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]

    for file in files:
        image_paths.append(str(file))
        labels.append(label)

image_paths = np.array(image_paths)
labels = np.array(labels)

# 3. Recreate EXACT same stratified split
X_train, X_temp, y_train, y_temp = train_test_split(
    image_paths,
    labels,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_temp
)

# 4. Load and preprocess test images
def load_image(path, label):

    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32) / 255.0

    return image, label

test_ds = tf.data.Dataset.from_tensor_slices(
    (X_test, y_test)
)

test_ds = test_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.batch(BATCH_SIZE)

# 6. Evaluate model
loss, accuracy = model.evaluate(test_ds)

print("\nFINAL TEST ACCURACY:", round(accuracy * 100, 2), "%")
print("TEST LOSS:", round(loss, 4))

# 7. Predict test images
predictions = model.predict(test_ds)

y_pred = (predictions.flatten() >= 0.5).astype(int)

# 8. Actual distribution
print("\nACTUAL CLASS DISTRIBUTION")

for i, name in enumerate(CLASS_NAMES):
    print(name, ":", np.sum(y_test == i))

# 9. Predicted distribution
print("\nPREDICTED CLASS DISTRIBUTION")

for i, name in enumerate(CLASS_NAMES):
    print(name, ":", np.sum(y_pred == i))

# 10. Classification report
print("\nCLASSIFICATION REPORT\n")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Negative", "With Wrench"],
    zero_division=0
))

# 11. Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("CONFUSION MATRIX")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "With Wrench"]
)

disp.plot(cmap="Blues", values_format="d")

plt.title("Wrench Detection Confusion Matrix")
plt.tight_layout()
plt.savefig("model/confusion_matrix.png")

plt.show()

print("\nEvaluation completed successfully!")
