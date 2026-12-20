
import os
import json
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# =====================================
# 1. CONFIGURATION
# =====================================

DATASET_DIR = Path("dataset")
MODEL_DIR = Path("model")

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 20
SEED = 42

CLASS_NAMES = ["negative", "with wrench"]

# =====================================
# 2. LOAD IMAGE PATHS AND LABELS
# =====================================

image_paths = []
labels = []

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

for label, class_name in enumerate(CLASS_NAMES):

    class_folder = DATASET_DIR / class_name

    if not class_folder.exists():
        raise FileNotFoundError(
            f"Missing folder: {class_folder}"
        )

    files = [
        p for p in class_folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]

    for file in files:
        image_paths.append(str(file))
        labels.append(label)

image_paths = np.array(image_paths)
labels = np.array(labels)

print("\nTOTAL DATASET")
for i, name in enumerate(CLASS_NAMES):
    print(f"{name}: {np.sum(labels == i)}")

# =====================================
# 3. STRATIFIED TRAIN-TEST SPLIT
# =====================================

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

print("\nDATASET SPLIT")

for name, y in [
    ("Training", y_train),
    ("Validation", y_val),
    ("Testing", y_test)
]:
    print(f"\n{name}: {len(y)} images")
    for i, class_name in enumerate(CLASS_NAMES):
        print(f"{class_name}: {np.sum(y == i)}")

# =====================================
# 4. IMAGE PREPROCESSING
# =====================================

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

    return image, tf.cast(label, tf.float32)


def create_dataset(paths, labels, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            len(paths),
            seed=SEED
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


train_ds = create_dataset(X_train, y_train, True)
val_ds = create_dataset(X_val, y_val)
test_ds = create_dataset(X_test, y_test)

# =====================================
# 5. CLASS WEIGHTS
# =====================================

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=y_train
)

class_weights = {
    0: float(weights[0]),
    1: float(weights[1])
}

print("\nCLASS WEIGHTS:", class_weights)

# =====================================
# 6. CNN MODEL
# =====================================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.1)
])

model = tf.keras.Sequential([

    tf.keras.Input(shape=(224, 224, 3)),

    data_augmentation,

    tf.keras.layers.Conv2D(
        16, 3, activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        32, 3, activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        64, 3, activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(
        64, activation="relu"
    ),

    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(
        1, activation="sigmoid"
    )
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# 7. CALLBACKS
# =====================================

MODEL_PATH = MODEL_DIR / "saved_model.keras"

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.000001
    )
]

# =====================================
# 8. TRAIN MODEL
# =====================================

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================
# 9. SAVE MODEL
# =====================================

best_model = tf.keras.models.load_model(
    MODEL_PATH
)

best_model.save(MODEL_PATH)

with open(
    MODEL_DIR / "class_names.json",
    "w"
) as f:
    json.dump(CLASS_NAMES, f)

# =====================================
# 10. FINAL TEST EVALUATION
# =====================================

test_loss, test_accuracy = best_model.evaluate(
    test_ds
)

print("\nFINAL TEST RESULTS")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

print("\nTRAINING COMPLETED!")
print("Best model saved:", MODEL_PATH)
print("Class names saved successfully!")
