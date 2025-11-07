
# ============================================================
# Flask App — Emotion (Happy/Sad) Classifier (Final Updated)
# ============================================================
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
from tensorflow.keras.applications.efficientnet import preprocess_input
import numpy as np
import os
import json

import os, sys
import tensorflow as tf
from tensorflow.keras.models import load_model

MODEL_PATH = r"C:\Users\apoor\Downloads\Happy-vs-Sad-Image-Classification-main\models\happy_sad_model.h5" # absolute path
CLASS_MAP_PATH = r"C:\Users\apoor\Desktop\CLOUD\class_indices.json"

print("🧭 CWD:", os.getcwd())
print("📄 MODEL_PATH:", MODEL_PATH)
print("📏 File exists:", os.path.exists(MODEL_PATH))
print("📦 File size (bytes):", os.path.getsize(MODEL_PATH) if os.path.exists(MODEL_PATH) else "N/A")
print("🔧 TensorFlow:", tf.__version__)

model = load_model(MODEL_PATH, compile=False)
print("✅ Loaded model input_shape:", model.input_shape)

# ------------------------------------------------------------
# Initialize Flask app
# ------------------------------------------------------------
app = Flask(__name__)


if os.path.exists(CLASS_MAP_PATH):
    with open(CLASS_MAP_PATH) as f:
        class_indices = json.load(f)
    emotions = [cls for cls, idx in sorted(class_indices.items(), key=lambda x: x[1])]
else:
    # fallback (must match your training order exactly)
    emotions = ['happy', 'sad']

print(f"✅ Model loaded successfully: {MODEL_PATH}")
print("✅ Loaded class mapping:", emotions)

# ------------------------------------------------------------
# Prediction helper
# ------------------------------------------------------------
def predict_emotion(img_path):
    img = load_img(img_path, target_size=(256, 256), color_mode="rgb")
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array)

    # sigmoid output: preds = [[0.95]] or [[0.10]]
    prob = float(preds[0][0])
    label = 'sad' if prob > 0.5 else 'happy'
    confidence = prob if label == 'happy' else 1 - prob

    print("🔍 Raw model predictions:", preds)
    print(f"✅ Predicted Emotion: {label} (Confidence: {confidence:.2f})")

    return label, confidence


# ------------------------------------------------------------
# Flask Routes
# ------------------------------------------------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('file')
        if file:
            # ensure 'static' directory exists
            os.makedirs('static', exist_ok=True)

            filepath = os.path.join('static', file.filename)
            file.save(filepath)

            predicted_emotion, conf = predict_emotion(filepath)

            return render_template(
                'index.html',
                emotion=predicted_emotion.capitalize(),
                confidence=f"{conf*100:.2f}%",
                img_path=filepath
            )
    return render_template('index.html')

# ------------------------------------------------------------
# Run Flask server
# ------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)