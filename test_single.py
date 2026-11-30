import tensorflow as tf
import numpy as np
from PIL import Image

MODEL_PATH = r"D:\nail\models\final_cnn.keras"

ANEMIA_IMAGE = r"D:\nail\dataset_split\test\anemia\Anemic-Fin-010 (10).png"

NON_ANEMIA_IMAGE = r"D:\nail\dataset_split\test\non_anemia\Non-anemic-Fin-001 (2).png"


# -----------------------------
# LOAD MODEL
# -----------------------------
print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully")
print("Input shape :", model.input_shape)
print("Output shape:", model.output_shape)


# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")

    print("\nImage:", image_path)
    print("Original size:", image.size)

    # Same input size as CNN
    image = image.resize((224, 224))

    # Convert to NumPy
    image = np.array(image).astype("float32")

    # IMPORTANT:
    # Use this only if your training pipeline used rescale=1./255
    image = image / 255.0

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    # Prediction
    prediction = model.predict(image, verbose=0)

    probability = float(prediction[0][0])

    print("Raw model output:", probability)

    # Class mapping:
    # 0 = anemia
    # 1 = non_anemia

    if probability >= 0.5:
        result = "NON-ANEMIA"
        confidence = probability * 100
    else:
        result = "ANEMIA"
        confidence = (1 - probability) * 100

    print("Prediction:", result)
    print("Confidence:", f"{confidence:.2f}%")

    return probability


# -----------------------------
# TEST ANEMIA
# -----------------------------

print("\n================================")
print("TEST 1: ANEMIA IMAGE")
print("================================")

anemia_probability = predict_image(ANEMIA_IMAGE)


# -----------------------------
# TEST NON-ANEMIA
# -----------------------------

print("\n================================")
print("TEST 2: NON-ANEMIA IMAGE")
print("================================")

non_anemia_probability = predict_image(NON_ANEMIA_IMAGE)


# -----------------------------
# FINAL COMPARISON
# -----------------------------

print("\n================================")
print("FINAL COMPARISON")
print("================================")

print("Anemia image probability    :", anemia_probability)
print("Non-anemia image probability:", non_anemia_probability)