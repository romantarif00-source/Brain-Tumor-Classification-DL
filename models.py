import tensorflow as tf
from tensorflow.keras import layers, models
from .config import IMAGE_SIZE

def build_ann():
    return models.Sequential([
        layers.Input(shape=(*IMAGE_SIZE, 3)),
        layers.Rescaling(1.0 / 255),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.40),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(3, activation="softmax"),
    ], name="ANN_Baseline")

def build_cnn():
    return models.Sequential([
        layers.Input(shape=(*IMAGE_SIZE, 3)),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.40),
        layers.Dense(3, activation="softmax"),
    ], name="Custom_CNN")

def build_mobilenetv2():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    return models.Sequential([
        layers.Input(shape=(*IMAGE_SIZE, 3)),
        layers.Rescaling(1.0 / 127.5, offset=-1),
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.30),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.20),
        layers.Dense(3, activation="softmax"),
    ], name="MobileNetV2_TransferLearning")
