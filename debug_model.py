import tensorflow as tf
import numpy as np

from src.data_loader import load_datasets

MODEL_PATH = r"D:\nail\models\final_cnn.keras"

print("\n================================")
print("LOADING DATA")
print("================================")

train_ds, val_ds, test_ds = load_datasets()

model = tf.keras.models.load_model(MODEL_PATH)

print("\nClasses:")
print(["anemia", "non_anemia"])

print("\nModel:")
print("Input :", model.input_shape)
print("Output:", model.output_shape)


# --------------------------------
# CHECK RAW LABELS
# --------------------------------

print("\n================================")
print("CHECKING TEST LABELS")
print("================================")

all_labels = []
all_predictions = []

for images, labels in test_ds:

    predictions = model.predict(images, verbose=0)

    all_labels.extend(labels.numpy().flatten())
    all_predictions.extend(predictions.flatten())


all_labels = np.array(all_labels)
all_predictions = np.array(all_predictions)

print("\nLabel distribution:")

unique, counts = np.unique(all_labels, return_counts=True)

for u, c in zip(unique, counts):
    print(f"Class {u}: {c}")


# --------------------------------
# PREDICTION DISTRIBUTION
# --------------------------------

print("\n================================")
print("PREDICTION DISTRIBUTION")
print("================================")

print("Minimum :", all_predictions.min())
print("Maximum :", all_predictions.max())
print("Mean    :", all_predictions.mean())
print("Std     :", all_predictions.std())


# --------------------------------
# PREDICTION BY TRUE CLASS
# --------------------------------

print("\n================================")
print("PREDICTION BY TRUE CLASS")
print("================================")

for cls in [0, 1]:

    values = all_predictions[all_labels == cls]

    print(f"\nClass {cls}")
    print("Images :", len(values))
    print("Mean   :", values.mean())
    print("Std    :", values.std())
    print("Min    :", values.min())
    print("Max    :", values.max())


# --------------------------------
# SAMPLE PREDICTIONS
# --------------------------------

print("\n================================")
print("SAMPLE PREDICTIONS")
print("================================")

for i in range(min(30, len(all_predictions))):

    print(
        f"True={int(all_labels[i])} "
        f"Prediction={all_predictions[i]:.6f}"
    )