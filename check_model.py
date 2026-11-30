import tensorflow as tf
import numpy as np

MODEL_PATH = r"D:\nail\models\final_cnn.keras"

model = tf.keras.models.load_model(MODEL_PATH)

print("\n==============================")
print("MODEL WEIGHT CHECK")
print("==============================")

for layer in model.layers:
    weights = layer.get_weights()

    if weights:
        values = np.concatenate([
            w.flatten() for w in weights
        ])

        print(
            f"{layer.name:25} "
            f"mean={values.mean():.6f} "
            f"std={values.std():.6f} "
            f"min={values.min():.6f} "
            f"max={values.max():.6f}"
        )