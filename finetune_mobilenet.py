import os
import tensorflow as tf

from src.data_loader import load_datasets


# ==========================================
# SETTINGS
# ==========================================

MODEL_PATH = r"D:\nail\models\best_mobilenet.keras"

MODEL_FOLDER = r"D:\nail\models"

EPOCHS = 15

LEARNING_RATE = 1e-5


# ==========================================
# LOAD DATA
# ==========================================

print("\n================================")
print("LOADING DATA")
print("================================")

train_ds, val_ds, test_ds = load_datasets()


# ==========================================
# LOAD PREVIOUS MOBILENET MODEL
# ==========================================

print("\n================================")
print("LOADING MOBILENETV2")
print("================================")

model = tf.keras.models.load_model(
    MODEL_PATH
)


# ==========================================
# FIND MOBILENETV2 BASE MODEL
# ==========================================

base_model = None

for layer in model.layers:

    if isinstance(
        layer,
        tf.keras.Model
    ):

        if "mobilenet" in layer.name.lower():

            base_model = layer

            break


if base_model is None:

    raise ValueError(
        "MobileNetV2 base model not found."
    )


print(
    "Base model:",
    base_model.name
)


# ==========================================
# UNFREEZE BASE MODEL
# ==========================================

base_model.trainable = True


# Freeze most layers
for layer in base_model.layers[:-30]:

    layer.trainable = False


# Keep last 30 layers trainable
for layer in base_model.layers[-30:]:

    layer.trainable = True


# ==========================================
# SHOW TRAINABLE PARAMETERS
# ==========================================

trainable_count = sum(
    tf.keras.backend.count_params(
        weight
    )
    for weight in model.trainable_weights
)

non_trainable_count = sum(
    tf.keras.backend.count_params(
        weight
    )
    for weight in model.non_trainable_weights
)

print("\n================================")
print("FINE-TUNING PARAMETERS")
print("================================")

print(
    "Trainable parameters:",
    trainable_count
)

print(
    "Non-trainable parameters:",
    non_trainable_count
)


# ==========================================
# COMPILE
# ==========================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),

    loss="binary_crossentropy",

    metrics=[

        "accuracy",

        tf.keras.metrics.Precision(
            name="precision"
        ),

        tf.keras.metrics.Recall(
            name="recall"
        ),

        tf.keras.metrics.AUC(
            name="auc"
        )
    ]
)


# ==========================================
# CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(

        filepath=os.path.join(
            MODEL_FOLDER,
            "best_mobilenet_finetuned.keras"
        ),

        monitor="val_auc",

        mode="max",

        save_best_only=True,

        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(

        monitor="val_auc",

        mode="max",

        patience=4,

        restore_best_weights=True,

        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=2,

        min_lr=1e-7,

        verbose=1
    )
]


# ==========================================
# FINE-TUNE
# ==========================================

print("\n================================")
print("STARTING FINE-TUNING")
print("================================")

history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS,

    callbacks=callbacks
)


# ==========================================
# SAVE FINAL FINE-TUNED MODEL
# ==========================================

final_path = os.path.join(
    MODEL_FOLDER,
    "final_mobilenet_finetuned.keras"
)

model.save(final_path)

print("\n================================")
print("FINE-TUNING COMPLETED")
print("================================")

print(
    "Final model saved to:"
)

print(final_path)


# ==========================================
# TEST
# ==========================================

print("\n================================")
print("FINE-TUNED TEST RESULTS")
print("================================")

results = model.evaluate(
    test_ds,
    verbose=1
)

for name, value in zip(
    model.metrics_names,
    results
):

    print(
        f"{name}: {value:.4f}"
    )