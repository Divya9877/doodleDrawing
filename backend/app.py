import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
import numpy as np
from PIL import Image
import io
import tensorflow as tf
import wikipedia

app = Flask(__name__)
CORS(app)

# ✅ Load model and labels
model = tf.saved_model.load("final_model")
infer = model.signatures["serving_default"]
labels = np.load("labels.npy", allow_pickle=True)


# 🔥 IMAGE PREPROCESSING
def process_image(data_url):
    import base64
    from PIL import Image
    import numpy as np
    import io

    image_data = base64.b64decode(data_url.split(',')[1])
    image = Image.open(io.BytesIO(image_data)).convert('L')

    # Resize
    image = image.resize((28, 28))

    img = np.array(image)

    # 🔥 FIX 1: threshold (make it like QuickDraw)
    img = np.where(img > 150, 0, 255)

    # 🔥 FIX 2: invert
    img = 255 - img

    # 🔥 FIX 3: normalize
    img = img / 255.0

    # 🔥 FIX 4: reshape
    img = img.reshape(1, 28, 28, 1)

    return img


# 🔥 DYNAMIC KNOWLEDGE (Wikipedia)
def get_info(label):
    try:
        return wikipedia.summary(label + " object", sentences=2)
    except:
        return "No information available"


# ✅ Prediction API
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json['image']

        img = process_image(data)

        # ✅ FIXED INDENTATION
        input_tensor = tf.convert_to_tensor(img, dtype=tf.float32)
        output = infer(input_tensor)
        preds = list(output.values())[0].numpy()[0]

        idx = np.argmax(preds)
        confidence = float(preds[idx]) * 100

        label = str(labels[idx])

        # 🔥 Get dynamic explanation
        info = get_info(label)

        return jsonify({
            "label": label,
            "confidence": round(confidence, 2),
            "info": info
        })

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e)})


if __name__ == '__main__':
    app.run(debug=True)