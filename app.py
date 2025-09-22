import os
import numpy as np
import cv2
from flask import Flask, request, render_template, jsonify
from tensorflow.keras.models import load_model

# ========= CONFIG =========
MODEL_PATH  = r"C:\New folder\lonai\fud\converted_keras\keras_model.h5"
LABELS_PATH = r"C:\New folder\lonai\fud\converted_keras\labels.txt"
IMG_SIZE = 224                         
UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}
# =========================

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Load model ---
try:
    model = load_model(MODEL_PATH, compile=False)  # predict không cần compile
except Exception as e:
    raise RuntimeError(f"Không load được model: {e}")

# --- Load labels from labels.txt: "0 banh mi" -> "banh mi" ---
def load_labels_txt(path):
    labels = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ", 1)
            labels.append(parts[1] if len(parts) == 2 else parts[0])
    return labels

try:
    classes = load_labels_txt(LABELS_PATH)
except Exception as e:
    raise RuntimeError(f"Không load được labels: {e}")

print(f"[READY] Loaded {len(classes)} classes:", classes)

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(file_storage):
    # Đọc bytes -> BGR -> resize -> RGB -> [0,1] -> (1,H,W,3)
    data = np.frombuffer(file_storage.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Cannot decode image")
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route("/", methods=["GET"])
def index():
    # Hiển thị danh sách class để bạn kiểm tra trên UI
    return render_template("index.html", class_names=list(classes))

@app.route("/predict", methods=["POST"])
def predict():
    # Luôn trả JSON, kể cả khi có lỗi
    try:
        if "image" not in request.files:
            return jsonify({"error": "No file part 'image'"}), 400

        file = request.files["image"]
        # Với webcam blob mình đã đặt tên 'frame.jpg' nên pass qua allowed_file
        if not file.filename:
            file.filename = "frame.jpg"

        if not allowed_file(file.filename):
            return jsonify({"error": "File type not allowed"}), 400

        x = preprocess_image(file)
        probs = model.predict(x, verbose=0)[0]
        idx = int(np.argmax(probs))
        top3_idx = probs.argsort()[-3:][::-1]

        return jsonify({
            "prediction": str(classes[idx]),
            "confidence": float(probs[idx]),
            "top3": [
                {"label": str(classes[i]), "prob": float(probs[i])}
                for i in top3_idx
            ]
        }), 200

    except Exception as e:
        # Bắt mọi lỗi và trả JSON thay vì HTML
        return jsonify({"error": f"{type(e).__name__}: {str(e)}"}), 500

# Trả JSON cho một số lỗi HTTP phổ biến (phòng khi request sai method/route)
@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Route not found"}), 404

@app.errorhandler(405)
def method_not_allowed(_):
    return jsonify({"error": "Method not allowed"}), 405

if __name__ == "__main__":
    # Mở bằng http://127.0.0.1:5000 để bật được webcam (LAN IP thường bị chặn camera)
    app.run(host="0.0.0.0", port=5000, debug=True)
