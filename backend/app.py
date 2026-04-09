import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from PIL import Image
import io
import base64
import tensorflow as tf

from rag_engine import query_rag

app = Flask(__name__)
CORS(app)

# -------------------------------
# 📁 Paths
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "final_model")
LABELS_PATH = os.path.join(BASE_DIR, "labels.npy")

# -------------------------------
# 🧠 Load Model
# -------------------------------
model = tf.saved_model.load(MODEL_PATH)
infer = model.signatures["serving_default"]
labels = np.load(LABELS_PATH, allow_pickle=True)

print("✅ Model Loaded")

# -------------------------------
# 🖼️ IMAGE PREPROCESSING (FIXED)
# -------------------------------
def process_image(data_url):
    image_data = base64.b64decode(data_url.split(',')[1])
    image = Image.open(io.BytesIO(image_data)).convert('L')

    # Resize
    image = image.resize((28, 28), Image.Resampling.LANCZOS)
    img = np.array(image)

    # Normalize
    img = img / 255.0

    # Invert if background is white
    if np.mean(img) > 0.5:
        img = 1 - img

    # 🔥 CENTERING (VERY IMPORTANT)
    coords = np.argwhere(img > 0.2)
    if coords.size > 0:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        cropped = img[y_min:y_max, x_min:x_max]

        cropped = Image.fromarray((cropped * 255).astype(np.uint8))
        cropped = cropped.resize((28, 28), Image.Resampling.LANCZOS)

        img = np.array(cropped) / 255.0

    # reshape
    img = img.reshape(1, 28, 28, 1).astype(np.float32)

    return img

# -------------------------------
# 🔮 API
# -------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        img = process_image(data['image'])

        # Model prediction
        input_tensor = tf.convert_to_tensor(img)
        output = infer(input_tensor)
        preds = list(output.values())[0].numpy()[0]

        # Debug: print all predictions
        print("\n🔍 Predictions:")
        for i in range(len(labels)):
            print(f"{labels[i]} : {preds[i]:.4f}")

        # Get best prediction
        idx = int(np.argmax(preds))
        confidence = float(preds[idx]) * 100
        label = str(labels[idx])

        print(f"\n✅ Selected: {label} ({confidence:.2f}%)")

        # 🔥 Confidence filter
        if confidence < 60:
            return jsonify({
                "label": "Uncertain Drawing",
                "confidence": round(confidence, 2),
                "info": "Try drawing more clearly"
            })

        # 🔥 RAG
        info = query_rag(label)

        return jsonify({
            "label": label,
            "confidence": round(confidence, 2),
            "info": info
        })

    except Exception as e:
        print("❌ Error:", e)
        return jsonify({"error": str(e)})

# -------------------------------
# 🚀 Run
# -------------------------------
if __name__ == '__main__':
    app.run(debug=True)