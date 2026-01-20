from flask import Flask, request, jsonify
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app)

@app.route("/")
def home():
    return "Deepfake Detector Backend Running on Railway"

@app.route("/predict", methods=["POST"])
def predict():
    return jsonify({"result": "Real"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port)
