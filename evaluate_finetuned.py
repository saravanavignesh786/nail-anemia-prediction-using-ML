import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from src.data_loader import load_datasets


MODEL_PATH = (
    r"D:\nail\models"
    r"\best_mobilenet_finetuned.keras"
)


# Load data
train_ds, val_ds, test_ds = load_datasets()


# Load model
model = tf.keras.models.load_model(
    MODEL_PATH
)


# True labels
y_true = np.concatenate([
    y.numpy().reshape(-1)
    for _, y in test_ds
])


# Predictions
y_prob = model.predict(
    test_ds
)

y_prob = y_prob.reshape(-1)

y_pred = (
    y_prob >= 0.5
).astype(int)


# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n================================")
print("CONFUSION MATRIX")
print("================================")

print(cm)


# Classification report
print("\n================================")
print("CLASSIFICATION REPORT")
print("================================")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "anemia",
            "non_anemia"
        ],
        digits=4
    )
)


# AUC
auc = roc_auc_score(
    y_true,
    y_prob
)

print(
    f"\nROC-AUC: {auc:.4f}"
)


# Distribution
print("\nTrue distribution:")

print(
    "Anemia:",
    np.sum(y_true == 0)
)

print(
    "Non-anemia:",
    np.sum(y_true == 1)
)

print("\nPredicted distribution:")

print(
    "Anemia:",
    np.sum(y_pred == 0)
)

print(
    "Non-anemia:",
    np.sum(y_pred == 1)
)