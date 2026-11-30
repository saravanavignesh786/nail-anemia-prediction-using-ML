import os
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request
from PIL import Image
from werkzeug.utils import secure_filename


# ==========================================
# FLASK APP
# ==========================================

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ==========================================
# MODEL
# ==========================================

MODEL_PATH = r"D:\nail\models\final_cnn.keras"

print("Loading model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully!")


# ==========================================
# IMAGE SETTINGS
# ==========================================

IMG_SIZE = (224, 224)


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ==========================================
# PREDICTION
# ==========================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    # Check image
    if "image" not in request.files:

        return render_template(
            "index.html",
            error="Please select an image."
        )

    file = request.files["image"]

    if file.filename == "":

        return render_template(
            "index.html",
            error="Please select an image."
        )


    # ======================================
    # SAVE IMAGE
    # ======================================

    filename = secure_filename(
        file.filename
    )

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    file.save(filepath)


    # ======================================
    # LOAD IMAGE
    # ======================================

    image = Image.open(
        filepath
    ).convert("RGB")


    # ======================================
    # RESIZE
    # ======================================

    image = image.resize(
        IMG_SIZE
    )


    # ======================================
    # CONVERT TO ARRAY
    # ======================================

    image_array = np.array(
        image,
        dtype=np.float32
    )


    # ======================================
    # NORMALIZATION
    # ======================================

    image_array = image_array / 255.0


    # ======================================
    # ADD BATCH DIMENSION
    # ======================================

    image_array = np.expand_dims(
        image_array,
        axis=0
    )


    # ======================================
    # PREDICTION
    # ======================================

    prediction = model.predict(
        image_array,
        verbose=0
    )

    probability = float(
        prediction[0][0]
    )


    # ======================================
    # CLASSIFICATION
    # ======================================

    # Your dataset classes are:
    #
    # 0 = anemia
    # 1 = non_anemia
    #
    # Therefore:
    #
    # probability < 0.5 → anemia
    # probability >= 0.5 → non-anemia

    if probability >= 0.5:

        result = "Non-Anemia"

        confidence = probability * 100

    else:

        result = "Anemia"

        confidence = (
            1 - probability
        ) * 100


    confidence = round(
        confidence,
        2
    )


    # ======================================
    # DISPLAY IMAGE PATH
    # ======================================

    image_url = "/" + filepath.replace(
        "\\",
        "/"
    )


    # ======================================
    # RETURN RESULT
    # ======================================

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        image=image_url
    )


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True
    )