from pathlib import Path

import tensorflow as tf
from tensorflow.keras.applications import mobilenet_v2


IMG_SIZE = (224, 224)


def decode_and_resize_rgb(path):
    if isinstance(path, Path):
        path = str(path)
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.cast(image, tf.float32)
    return tf.image.resize_with_pad(
        image,
        IMG_SIZE[0],
        IMG_SIZE[1],
        method="bilinear",
        antialias=True
    )


@tf.function(reduce_retracing=True)
def preprocess_rgb_image(image):
    image = tf.convert_to_tensor(image)
    image = tf.cast(image, tf.float32)
    image = tf.ensure_shape(image, [None, None, 3])
    image = tf.image.resize_with_pad(
        image,
        IMG_SIZE[0],
        IMG_SIZE[1],
        method="bilinear",
        antialias=True
    )
    return mobilenet_v2.preprocess_input(image)


def load_and_preprocess_image(path):
    if isinstance(path, Path):
        path = str(path)
    return mobilenet_v2.preprocess_input(decode_and_resize_rgb(path))
