import os
import tensorflow as tf

from src.data_loader import load_datasets
from src.mobilenet_model import build_mobilenet


# ==========================================
# SETTINGS
# ==========================================

EPOCHS = 25

MODEL_FOLDER = r"D:\nail\models"

os.makedirs(MODEL_FOLDER, exist_ok=True)


# ==========================================
# LOAD DATA
# ==========================================

print("\n================================")
print("LOADING DATA")
print("================================")

train_ds, val_ds, test_ds = load_datasets()


# ==========================================
# BUILD MODEL
# ==========================================

print("\n================================")
print("BUILDING MOBILENETV2")
print("================================")

model = build_mobilenet()

model.summary()


# ==========================================
# COMPILE
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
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
            "best_mobilenet.keras"
        ),
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=5,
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
# TRAIN
# ==========================================

print("\n================================")
print("TRAINING MOBILENETV2")
print("================================")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)


# ==========================================
# SAVE FINAL MODEL
# ==========================================

final_path = os.path.join(
    MODEL_FOLDER,
    "final_mobilenet.keras"
)

model.save(final_path)

print("\nFinal model saved to:")
print(final_path)


# ==========================================
# TEST
# ==========================================

print("\n================================")
print("MOBILENETV2 TEST RESULTS")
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

print("\n================================")
print("TRAINING COMPLETED")
print("================================")