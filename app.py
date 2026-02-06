from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model("plant_model.h5")

# Class labels (AUTO from model)
class_names = model.classes if hasattr(model, "classes") else None

IMG_SIZE = 224

def prepare_image(image):
    img = Image.open(image).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]

    img = prepare_image(file)
    prediction = model.predict(img)

    class_index = np.argmax(prediction)
    confidence = float(np.max(prediction)) * 100

    # If class names not stored, define manually
    labels = os.listdir("dataset") if os.path.exists("dataset") else [
        "Healthy", "Disease"
    ]

    return jsonify({
        "disease": labels[class_index],
        "confidence": f"{confidence:.2f}%"
    })

if __name__ == "__main__":
    app.run(debug=True)