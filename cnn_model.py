import tensorflow as tf
from tensorflow.keras import layers, models


def build_cnn():

    model = models.Sequential([

        # Input
        layers.Input(
            shape=(224, 224, 3)
        ),

        # Rescale pixels
        layers.Rescaling(
            1.0 / 255
        ),

        # Data augmentation
        layers.RandomFlip(
            "horizontal"
        ),

        layers.RandomRotation(
            0.08
        ),

        layers.RandomZoom(
            0.10
        ),

        layers.RandomContrast(
            0.10
        ),

        # CNN Block 1
        layers.Conv2D(
            32,
            (3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(
            (2, 2)
        ),

        # CNN Block 2
        layers.Conv2D(
            64,
            (3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(
            (2, 2)
        ),

        # CNN Block 3
        layers.Conv2D(
            128,
            (3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(
            (2, 2)
        ),

        # CNN Block 4
        layers.Conv2D(
            256,
            (3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(
            (2, 2)
        ),

        # Regularization
        layers.Dropout(
            0.30
        ),

        # Convert feature maps to vector
        layers.GlobalAveragePooling2D(),

        # Dense layer
        layers.Dense(
            128,
            activation="relu"
        ),

        layers.Dropout(
            0.40
        ),

        # Binary output
        layers.Dense(
            1,
            activation="sigmoid"
        )
    ])

    return model