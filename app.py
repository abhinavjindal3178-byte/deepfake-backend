from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from detector import predict_image

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/detect", methods=["POST"])
def detect_image():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    image_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(image_path)

    result = predict_image(image_path)

    return jsonify({
        "prediction": result["class_id"],
        "confidence": result["confidence"]
    })



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
