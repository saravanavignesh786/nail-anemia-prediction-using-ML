import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from src.data_loader import load_datasets


MODEL_PATH = r"D:\nail\models\best_mobilenet.keras"


# ==========================================
# LOAD DATA
# ==========================================

train_ds, val_ds, test_ds = load_datasets()


# ==========================================
# LOAD MODEL
# ==========================================

model = tf.keras.models.load_model(
    MODEL_PATH
)


# ==========================================
# TRUE LABELS
# ==========================================

y_true = np.concatenate([
    y.numpy().reshape(-1)
    for _, y in test_ds
])


# ==========================================
# PREDICTIONS
# ==========================================

y_prob = model.predict(
    test_ds
)

y_prob = y_prob.reshape(-1)

y_pred = (
    y_prob >= 0.5
).astype(int)


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n================================")
print("CONFUSION MATRIX")
print("================================")

print(cm)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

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


# ==========================================
# ROC-AUC
# ==========================================

auc = roc_auc_score(
    y_true,
    y_prob
)

print(
    f"\nROC-AUC: {auc:.4f}"
)


# ==========================================
# DISTRIBUTION
# ==========================================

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