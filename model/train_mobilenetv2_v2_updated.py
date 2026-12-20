import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications import mobilenet_v2

from mobilenetv2_preprocessing import IMG_SIZE, decode_and_resize_rgb


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = MODEL_DIR / "train_val_manifest_updated.csv"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
MODEL_PATH = MODEL_DIR / "mobilenetv2_candidate_v2_updated.keras"
HISTORY_PATH = MODEL_DIR / "mobilenetv2_candidate_v2_updated_history.csv"
VALIDATION_REPORT_PATH = (
    MODEL_DIR / "mobilenetv2_candidate_v2_updated_validation_report.json"
)
TEST_REPORT_PATH = (
    MODEL_DIR / "mobilenetv2_candidate_v2_updated_test_report.json"
)
VALIDATION_MATRIX_PATH = (
    MODEL_DIR / "mobilenetv2_candidate_v2_updated_validation_confusion_matrix.csv"
)
TEST_MATRIX_PATH = (
    MODEL_DIR / "mobilenetv2_candidate_v2_updated_test_confusion_matrix.csv"
)
CONFIG_PATH = MODEL_DIR / "mobilenetv2_candidate_v2_updated_config.json"

EXPECTED_CLASS_NAMES = ["negative", "with wrench"]
EXPECTED_SPLITS = {"train", "validation", "testing"}
SEED = 42
BATCH_SIZE = 16
HEAD_EPOCHS = 30
FINE_TUNE_EPOCHS = 15
FINE_TUNE_LAYER_COUNT = 30
CLASSIFICATION_THRESHOLD = 0.5


def load_manifest():
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing updated manifest: {MANIFEST_PATH}")
    if not CLASS_NAMES_PATH.is_file():
        raise FileNotFoundError(f"Missing class mapping: {CLASS_NAMES_PATH}")

    with CLASS_NAMES_PATH.open("r", encoding="utf-8") as class_file:
        class_names = json.load(class_file)
    if class_names != EXPECTED_CLASS_NAMES:
        raise ValueError(
            f"Expected class order {EXPECTED_CLASS_NAMES}, got {class_names}"
        )

    records = {split: [] for split in EXPECTED_SPLITS}
    with MANIFEST_PATH.open("r", newline="", encoding="utf-8") as manifest_file:
        reader = csv.DictReader(manifest_file)
        required_columns = {
            "path",
            "label",
            "class_name",
            "split",
            "capture_group",
        }
        if reader.fieldnames is None or set(reader.fieldnames) != required_columns:
            raise ValueError(
                f"Unexpected manifest columns: {reader.fieldnames}; "
                f"expected {sorted(required_columns)}"
            )

        for row in reader:
            split = row["split"].strip().lower()
            if split not in EXPECTED_SPLITS:
                raise ValueError(f"Invalid split name: {split}")

            label = int(row["label"])
            if label not in {0, 1}:
                raise ValueError(f"Invalid manifest label: {label}")
            if row["class_name"].strip() != class_names[label]:
                raise ValueError(
                    f"Manifest label/class mismatch: {row['path']} "
                    f"labels {row['class_name']} as {label}"
                )

            relative_path = Path(row["path"])
            if (
                relative_path.is_absolute()
                or len(relative_path.parts) < 3
                or relative_path.parts[0] != "dataset"
                or relative_path.parts[1] != class_names[label]
            ):
                raise ValueError(
                    f"Manifest label/path mismatch: {row['path']} -> {label}"
                )

            image_path = PROJECT_ROOT / relative_path
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Manifest image not found: {image_path}"
                )

            records[split].append({
                "path": str(image_path),
                "label": label,
                "split": split,
                "group": row["capture_group"].strip(),
            })

    for split in ("train", "validation", "testing"):
        split_records = records[split]
        if not split_records:
            raise ValueError(f"Manifest must contain {split} records.")
        if {row["label"] for row in split_records} != {0, 1}:
            raise ValueError(f"{split} split must contain both classes.")

    for left_name, left_split in (
        ("train", "train"),
        ("validation", "validation"),
        ("testing", "testing"),
    ):
        for right_name in ("train", "validation", "testing"):
            if right_name == left_name:
                continue
            left_groups = {row["group"] for row in records[left_split]}
            right_groups = {row["group"] for row in records[right_name]}
            if left_groups & right_groups:
                raise ValueError(
                    f"Capture group leakage between {left_name} and {right_name}"
                )

    return records["train"], records["validation"], records["testing"], class_names


def create_augmentation():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=SEED),
        tf.keras.layers.RandomRotation(
            0.06,
            fill_mode="reflect",
            seed=SEED + 1,
        ),
        tf.keras.layers.RandomZoom(
            height_factor=(-0.08, 0.08),
            width_factor=(-0.08, 0.08),
            fill_mode="reflect",
            seed=SEED + 2,
        ),
    ], name="training_augmentation")


def create_dataset(records, augmentation=None, shuffle=False):
    paths = np.asarray([row["path"] for row in records], dtype=str)
    labels = np.asarray([row["label"] for row in records], dtype=np.float32)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if shuffle:
        dataset = dataset.shuffle(len(records), seed=SEED)

    def load_sample(path, label):
        image = decode_and_resize_rgb(path)
        if augmentation is not None:
            image = augmentation(image, training=True)
        image = mobilenet_v2.preprocess_input(image)
        return image, label

    return (
        dataset
        .map(load_sample, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )


def verify_batch(split_name, dataset, expected_count):
    images, labels = next(iter(dataset.take(1)))
    image_values = images.numpy()
    label_values = labels.numpy()
    expected_batch_size = min(BATCH_SIZE, expected_count)

    if tuple(images.shape) != (expected_batch_size, *IMG_SIZE, 3):
        raise ValueError(
            f"{split_name} image batch has shape {images.shape}, "
            f"expected {(expected_batch_size, *IMG_SIZE, 3)}"
        )
    if tuple(labels.shape) != (expected_batch_size,):
        raise ValueError(
            f"{split_name} labels have shape {labels.shape}, "
            f"expected {(expected_batch_size,)}"
        )
    if not np.isfinite(image_values).all():
        raise ValueError(f"{split_name} batch contains non-finite pixels.")
    if not np.isin(label_values, [0.0, 1.0]).all():
        raise ValueError(f"{split_name} batch has invalid labels.")

    value_min = float(image_values.min())
    value_max = float(image_values.max())
    if value_min < -1.0001 or value_max > 1.0001:
        raise ValueError(
            f"{split_name} pixel range [{value_min}, {value_max}] "
            "is outside [-1, 1]"
        )

    print(
        f"{split_name} preflight: images={tuple(images.shape)} "
        f"labels={tuple(labels.shape)} dtype={images.dtype.name} "
        f"range=[{value_min:.6f}, {value_max:.6f}]"
    )


def build_model():
    backbone = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
        name="mobilenetv2_backbone",
    )
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3), name="mobilenetv2_input")
    features = backbone(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(features)
    features = tf.keras.layers.Dropout(0.25, name="head_dropout")(features)
    outputs = tf.keras.layers.Dense(
        1,
        activation="sigmoid",
        name="with_wrench_probability",
    )(features)
    return tf.keras.Model(
        inputs,
        outputs,
        name="mobilenetv2_candidate_updated",
    )


def compile_model(model, learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )


def create_callbacks(checkpoint_path):
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def validation_baseline_loss(validation_records):
    labels = np.asarray([row["label"] for row in validation_records])
    positive_rate = float(labels.mean())
    epsilon = np.finfo(np.float64).eps
    positive_rate = np.clip(positive_rate, epsilon, 1.0 - epsilon)
    return float(
        -positive_rate * np.log(positive_rate)
        - (1.0 - positive_rate) * np.log(1.0 - positive_rate)
    )


def write_history(phases):
    rows = []
    metric_names = set()
    for phase_name, history in phases:
        for epoch_index in range(len(history.epoch)):
            row = {"phase": phase_name, "epoch": epoch_index + 1}
            for metric_name, values in history.history.items():
                row[metric_name] = values[epoch_index]
                metric_names.add(metric_name)
            rows.append(row)

    with HISTORY_PATH.open("w", newline="", encoding="utf-8") as history_file:
        writer = csv.DictWriter(
            history_file,
            fieldnames=["phase", "epoch"] + sorted(metric_names),
        )
        writer.writeheader()
        writer.writerows(rows)


def save_evaluation_outputs(
    split_name,
    model,
    dataset,
    labels,
    class_names,
):
    probabilities = model.predict(dataset, verbose=0).reshape(-1)
    predictions = (probabilities >= CLASSIFICATION_THRESHOLD).astype(int)
    report = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])

    if split_name == "validation":
        report_path = VALIDATION_REPORT_PATH
        matrix_path = VALIDATION_MATRIX_PATH
    else:
        report_path = TEST_REPORT_PATH
        matrix_path = TEST_MATRIX_PATH

    with report_path.open("w", encoding="utf-8") as report_file:
        json.dump({
            "split": split_name,
            "threshold": CLASSIFICATION_THRESHOLD,
            "class_names": class_names,
            "classification_report": report,
        }, report_file, indent=2)

    with matrix_path.open("w", newline="", encoding="utf-8") as matrix_file:
        writer = csv.writer(matrix_file)
        writer.writerow(["true_label", *class_names])
        for label_index, row in enumerate(matrix):
            writer.writerow([class_names[label_index], *row.tolist()])

    print(f"\n{split_name.upper()} CLASSIFICATION REPORT")
    print(classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=class_names,
        digits=4,
        zero_division=0,
    ))
    print(f"{split_name.upper()} CONFUSION MATRIX (rows=true, columns=predicted)")
    print(matrix)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        action="store_true",
        help="Start fitting after manifest and split preflight checks pass.",
    )
    args = parser.parse_args()

    train_records, validation_records, testing_records, class_names = load_manifest()
    train_labels = np.asarray([row["label"] for row in train_records])
    validation_labels = np.asarray([row["label"] for row in validation_records])
    testing_labels = np.asarray([row["label"] for row in testing_records])

    print(
        "Preprocessing: RGB decode, resize_with_pad to 224x224, "
        "official MobileNetV2 preprocess_input -> [-1,1]"
    )
    print("Train counts:", {
        class_names[label]: int(np.sum(train_labels == label))
        for label in (0, 1)
    })
    print("Validation counts:", {
        class_names[label]: int(np.sum(validation_labels == label))
        for label in (0, 1)
    })
    print("Testing counts (manifest only):", {
        class_names[label]: int(np.sum(testing_labels == label))
        for label in (0, 1)
    })

    tf.keras.utils.set_random_seed(SEED)
    augmentation = create_augmentation()
    train_dataset = create_dataset(
        train_records,
        augmentation=augmentation,
        shuffle=True,
    )
    validation_dataset = create_dataset(validation_records)
    verify_batch("Train", train_dataset, len(train_records))
    verify_batch("Validation", validation_dataset, len(validation_records))

    if not args.train:
        print(
            "Preflight passed. Testing images were not loaded or evaluated. "
            "No training started; pass --train to fit."
        )
        return

    outputs = (
        MODEL_PATH,
        HISTORY_PATH,
        VALIDATION_REPORT_PATH,
        TEST_REPORT_PATH,
        VALIDATION_MATRIX_PATH,
        TEST_MATRIX_PATH,
        CONFIG_PATH,
    )
    existing_outputs = [str(path) for path in outputs if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing updated outputs: "
            + ", ".join(existing_outputs)
        )

    history_phases = []
    baseline_loss = validation_baseline_loss(validation_records)
    fine_tuning_attempted = False
    fine_tuning_selected = False

    with tempfile.TemporaryDirectory(
        prefix=".mobilenetv2_updated_",
        dir=MODEL_DIR,
    ) as temporary_directory:
        temporary_path = Path(temporary_directory)
        head_checkpoint = temporary_path / "head_best.keras"

        model = build_model()
        if model.input_shape != (None, *IMG_SIZE, 3):
            raise ValueError(f"Unexpected model input shape: {model.input_shape}")
        print("Model input shape:", model.input_shape)

        compile_model(model, learning_rate=1e-3)
        head_history = model.fit(
            train_dataset,
            validation_data=validation_dataset,
            epochs=HEAD_EPOCHS,
            callbacks=create_callbacks(head_checkpoint),
            shuffle=False,
            verbose=1,
        )
        history_phases.append(("frozen_backbone", head_history))
        head_best_val_loss = float(min(head_history.history["val_loss"]))

        best_head_model = tf.keras.models.load_model(head_checkpoint)
        if head_best_val_loss < baseline_loss:
            fine_tuning_attempted = True
            backbone = best_head_model.get_layer("mobilenetv2_backbone")
            backbone.trainable = True
            for layer in backbone.layers[:-FINE_TUNE_LAYER_COUNT]:
                layer.trainable = False
            for layer in backbone.layers:
                if isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False

            compile_model(best_head_model, learning_rate=1e-5)
            fine_tune_checkpoint = temporary_path / "fine_tune_best.keras"
            fine_tune_history = best_head_model.fit(
                train_dataset,
                validation_data=validation_dataset,
                epochs=FINE_TUNE_EPOCHS,
                callbacks=create_callbacks(fine_tune_checkpoint),
                shuffle=False,
                verbose=1,
            )
            history_phases.append(
                ("upper_backbone_fine_tuning", fine_tune_history)
            )
            fine_tune_best_val_loss = float(
                min(fine_tune_history.history["val_loss"])
            )
            if fine_tune_best_val_loss < head_best_val_loss:
                selected_checkpoint = fine_tune_checkpoint
                selected_val_loss = fine_tune_best_val_loss
                fine_tuning_selected = True
            else:
                selected_checkpoint = head_checkpoint
                selected_val_loss = head_best_val_loss
        else:
            selected_checkpoint = head_checkpoint
            selected_val_loss = head_best_val_loss

        selected_model = tf.keras.models.load_model(selected_checkpoint)
        selected_model.save(MODEL_PATH)

    write_history(history_phases)
    save_evaluation_outputs(
        "validation",
        selected_model,
        validation_dataset,
        validation_labels,
        class_names,
    )

    print("FINAL TEST EVALUATION STARTING: Testing images are now isolated for use.")
    testing_dataset = create_dataset(testing_records)
    verify_batch("Testing", testing_dataset, len(testing_records))
    save_evaluation_outputs(
        "testing",
        selected_model,
        testing_dataset,
        testing_labels,
        class_names,
    )

    configuration = {
        "architecture": "MobileNetV2",
        "weights": "imagenet",
        "include_top": False,
        "class_mapping": {
            name: index for index, name in enumerate(class_names)
        },
        "manifest_path": "model/train_val_manifest_updated.csv",
        "used_splits": ["train", "validation", "testing"],
        "test_images_loaded_only_for_final_evaluation": True,
        "input_shape": [224, 224, 3],
        "preprocessing": {
            "decode": "RGB, 3 channels",
            "resize": "tf.image.resize_with_pad (aspect ratio preserved)",
            "resize_size": [224, 224],
            "pixel_values_before_model":
                "MobileNetV2 preprocess_input output [-1,1]",
            "preprocess_function":
                "tf.keras.applications.mobilenet_v2.preprocess_input",
        },
        "augmentation": {
            "training_only": True,
            "horizontal_flip": True,
            "rotation_factor": 0.06,
            "zoom_factor": 0.08,
            "fill_mode": "reflect",
        },
        "batch_size": BATCH_SIZE,
        "head_epochs_max": HEAD_EPOCHS,
        "fine_tune_epochs_max": FINE_TUNE_EPOCHS,
        "fine_tuning_performed": fine_tuning_attempted,
        "fine_tuning_selected_for_candidate": fine_tuning_selected,
        "selected_phase": (
            "upper_backbone_fine_tuning"
            if fine_tuning_selected
            else "frozen_backbone"
        ),
        "fine_tune_layers": FINE_TUNE_LAYER_COUNT,
        "fine_tune_batch_normalization": False,
        "head_learning_rate": 1e-3,
        "fine_tune_learning_rate": 1e-5,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "best_validation_loss": selected_val_loss,
        "head_best_validation_loss": head_best_val_loss,
        "validation_constant_prevalence_baseline_loss": baseline_loss,
        "seed": SEED,
        "train_counts": {
            class_names[label]: int(np.sum(train_labels == label))
            for label in (0, 1)
        },
        "validation_counts": {
            class_names[label]: int(np.sum(validation_labels == label))
            for label in (0, 1)
        },
        "testing_counts": {
            class_names[label]: int(np.sum(testing_labels == label))
            for label in (0, 1)
        },
    }
    with CONFIG_PATH.open("w", encoding="utf-8") as config_file:
        json.dump(configuration, config_file, indent=2)

    print("Updated candidate model saved:", MODEL_PATH)
    print("Training history saved:", HISTORY_PATH)
    print("Validation report saved:", VALIDATION_REPORT_PATH)
    print("Testing report saved:", TEST_REPORT_PATH)
    print("Model configuration saved:", CONFIG_PATH)


if __name__ == "__main__":
    main()
