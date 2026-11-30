import tensorflow as tf
import numpy as np
from pathlib import Path

MODEL_PATH = r"D:\nail\models\final_cnn.keras"

ANEMIA_DIR = Path(r"D:\nail\dataset_split\test\anemia")
NON_ANEMIA_DIR = Path(r"D:\nail\dataset_split\test\non_anemia")

IMG_SIZE = (224, 224)

model = tf.keras.models.load_model(MODEL_PATH)

print("\n==============================")
print("MODEL TEST")
print("==============================")

print("Input :", model.input_shape)
print("Output:", model.output_shape)


def predict_image(path):

    img = tf.keras.utils.load_img(
        path,
        target_size=IMG_SIZE
    )

    img = tf.keras.utils.img_to_array(img)

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)[0][0]

    return prediction


# Test several anemia images
print("\nANEMIA IMAGES")

anemia_files = list(ANEMIA_DIR.glob("*"))[:10]

for file in anemia_files:

    p = predict_image(file)

    print(
        f"{file.name:40} -> {p:.6f}"
    )


# Test several non-anemia images
print("\nNON-ANEMIA IMAGES")

non_anemia_files = list(NON_ANEMIA_DIR.glob("*"))[:10]

for file in non_anemia_files:

    p = predict_image(file)

    print(
        f"{file.name:40} -> {p:.6f}"
    )