import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

from src.data_loader import load_datasets


MODEL_PATH = r"D:\nail\models\best_cnn.keras"


# Load dataset
train_ds, val_ds, test_ds = load_datasets()

# Load best model
model = tf.keras.models.load_model(MODEL_PATH)

print("\n================================")
print("MODEL EVALUATION")
print("================================")

# True labels
y_true = np.concatenate([
    y.numpy().reshape(-1)
    for _, y in test_ds
])

# Predictions
y_prob = model.predict(test_ds)

y_prob = y_prob.reshape(-1)

# Convert probability to class
y_pred = (y_prob >= 0.5).astype(int)


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\nClassification Report:")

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


# ==========================================
# AUC
# ==========================================

auc = roc_auc_score(
    y_true,
    y_prob
)

print(
    f"\nROC-AUC: {auc:.4f}"
)


# ==========================================
# CLASS DISTRIBUTION
# ==========================================

print("\nTrue class distribution:")

print(
    "Anemia:",
    np.sum(y_true == 0)
)

print(
    "Non-anemia:",
    np.sum(y_true == 1)
)

print("\nPredicted class distribution:")

print(
    "Anemia:",
    np.sum(y_pred == 0)
)

print(
    "Non-anemia:",
    np.sum(y_pred == 1)
)