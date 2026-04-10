import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from PIL import Image
import io
import base64
import tensorflow as tf
import cv2
import requests

from rag_engine import query_rag

app = Flask(__name__)
CORS(app)

# -------------------------------
# 📁 Paths
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL1_PATH = os.path.join(BASE_DIR, "final_model")
LABELS1_PATH = os.path.join(BASE_DIR, "labels.npy")

MODEL2_PATH = os.path.join(BASE_DIR, "doodle_model")
LABELS2_PATH = os.path.join(BASE_DIR, "doodle_labels.npy")

# -------------------------------
# 🧠 Load Models
# -------------------------------
model1 = tf.saved_model.load(MODEL1_PATH)
infer1 = model1.signatures["serving_default"]
labels1 = np.load(LABELS1_PATH, allow_pickle=True)

model2 = tf.saved_model.load(MODEL2_PATH)
infer2 = model2.signatures["serve"]
labels2 = np.load(LABELS2_PATH, allow_pickle=True)

print("✅ Both models loaded")

# -------------------------------
# ⚙️ Config
# -------------------------------
THRESHOLD = 50

# -------------------------------
# 🤖 LLM FUNCTION (OLLAMA PHI)
# -------------------------------
def get_llm_response(prompt):
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "phi",
                "prompt": prompt,
                "stream": False
            }
        )
        return response.json().get("response", None)
    except Exception as e:
        print("❌ LLM Error:", e)
        return None

# -------------------------------
# 🖼️ IMAGE PREPROCESSING
# -------------------------------
def process_image(data_url):
    image_data = base64.b64decode(data_url.split(',')[1])
    image = Image.open(io.BytesIO(image_data)).convert('L')

    image = image.resize((128, 128), Image.Resampling.LANCZOS)
    img = np.array(image) / 255.0

    if np.mean(img) > 0.5:
        img = 1 - img

    img = cv2.GaussianBlur(img, (3,3), 0)
    img = (img > np.mean(img)).astype(np.float32)

    coords = np.argwhere(img > 0)
    if coords.size > 0:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        img = img[y_min:y_max, x_min:x_max]

    img = (img * 255).astype(np.uint8)
    kernel = np.ones((3,3), np.uint8)
    img = cv2.dilate(img, kernel, iterations=1)

    img = Image.fromarray(img)
    img = img.resize((28, 28), Image.Resampling.LANCZOS)

    img = np.array(img) / 255.0
    img = img.reshape(1, 28, 28, 1).astype(np.float32)

    return img

# -------------------------------
# 🔮 PREDICTION LOGIC
# -------------------------------
def predict_from_models(img):
    input_tensor = tf.convert_to_tensor(img)

    out1 = infer1(keras_tensor=input_tensor)
    preds1 = list(out1.values())[0].numpy()[0]

    out2 = infer2(keras_tensor=input_tensor)
    preds2 = list(out2.values())[0].numpy()[0]

    idx1 = int(np.argmax(preds1))
    idx2 = int(np.argmax(preds2))

    conf1 = float(preds1[idx1])
    conf2 = float(preds2[idx2])

    label1 = str(labels1[idx1])
    label2 = str(labels2[idx2])

    print(f"Model1: {label1} ({conf1:.2f})")
    print(f"Model2: {label2} ({conf2:.2f})")

    if label1 == label2:
        return label1, ((conf1 + conf2) / 2) * 100
    else:
        return (label1, conf1 * 100) if conf1 > conf2 else (label2, conf2 * 100)

# -------------------------------
# ✏️ PREDICT API
# -------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        img = process_image(data['image'])

        label, confidence = predict_from_models(img)

        print(f"✅ Final: {label} ({confidence:.2f}%)")

        return jsonify({
            "label": label,
            "confidence": round(float(confidence), 2),
            "info": None  # explanation only after user confirms
        })

    except Exception as e:
        print("❌ Error:", e)
        return jsonify({"error": str(e)})

# -------------------------------
# 👍 CONFIRM API (LLM FIRST)
# -------------------------------
@app.route('/confirm', methods=['POST'])
def confirm():
    try:
        data = request.json
        label = data['label']
        correct = data['correct']

        # ❌ User says wrong
        if not correct:
            return jsonify({
                "info": "❌ Please draw again more clearly."
            })

        # ✅ Use LLM FIRST
        prompt = f"""
Explain what a {label} is in simple, clear, and interesting way for a student.
"""

        info = get_llm_response(prompt)

        # 🔁 fallback to RAG if LLM fails
        if not info:
            print("⚠️ LLM failed, using RAG")
            rag_info = query_rag(label)

            if rag_info:
                info = rag_info
            else:
                info = f"{label} detected."

        return jsonify({
            "info": info
        })

    except Exception as e:
        print("❌ Confirm Error:", e)
        return jsonify({"error": str(e)})

# -------------------------------
# 📤 UPLOAD API
# -------------------------------
@app.route('/predict_upload', methods=['POST'])
def predict_upload():
    try:
        data = request.json
        img = process_image(data['image'])

        label, confidence = predict_from_models(img)

        print(f"[UPLOAD] ✅ Final: {label} ({confidence:.2f}%)")

        return jsonify({
            "label": label,
            "confidence": round(float(confidence), 2),
            "info": None
        })

    except Exception as e:
        print("❌ Upload Error:", e)
        return jsonify({"error": str(e)})

# -------------------------------
# 🚀 RUN
# -------------------------------
if __name__ == '__main__':
    app.run(debug=False)