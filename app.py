"""
app.py

Flask backend for the SignSpeakAI web frontend. This is the recommended
way to run/demo the project — a single command starts a local web app
covering both directions of the system described in the project brief:

    Sign (webcam) --> Text + Audio        (/api/predict)
    Text or Speech --> Sign cards         (/api/text-to-sign, /api/sign-card)

The browser owns the camera and microphone (via getUserMedia /
the Web Speech API) and talks to this backend over a small JSON API, so
there's no native GUI window and it works the same on Windows/Mac/Linux.

Run with:
    python app.py
Then open http://127.0.0.1:5000 in a browser.
"""

import base64
import io
import os
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_file, render_template

from sign_utils import (
    MODEL_PKL_PATH,
    SIGN_IMAGES_DIR,
    create_hand_landmarker_for_images,
    is_valid_feature_vector,
    landmarks_to_feature_vector,
)
from text_to_sign import _tokenize, _get_or_create_card

app = Flask(__name__)

# --- Load model + detector once at startup -------------------------------
_model = None
_model_labels = []
try:
    import joblib
    _model = joblib.load(MODEL_PKL_PATH)
    _model_labels = sorted(list(_model.classes_))
    print(f"✅ Loaded model with labels: {_model_labels}")
except Exception:
    print("ℹ️  No trained model found yet — Sign→Text will only recognise "
          "the built-in rule-based gestures until you train one "
          "(collect_data.py then train_model.py).")

_detector = create_hand_landmarker_for_images(num_hands=1)


def _detect_rule_based_gesture(hand):
    fingers = [1 if hand[4].x < hand[3].x else 0]
    for tip in (8, 12, 16, 20):
        fingers.append(1 if hand[tip].y < hand[tip - 2].y else 0)
    gestures = {
        (0, 0, 0, 0, 0): "Hello",
        (1, 1, 1, 1, 1): "Stop",
        (1, 0, 0, 0, 0): "Yes",
        (0, 1, 1, 0, 0): "No",
        (1, 1, 0, 0, 1): "OK",
    }
    return gestures.get(tuple(fingers))


@app.route("/")
def index():
    return render_template(
        "index.html",
        model_ready=_model is not None,
        labels=_model_labels,
    )


@app.route("/api/status")
def status():
    return jsonify({
        "model_ready": _model is not None,
        "labels": _model_labels,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    """Accepts a single JPEG/PNG frame (as a data URL or raw base64) and
    returns the recognised sign (rule-based first, ML model as fallback)
    plus the hand landmark points so the frontend can draw the skeleton
    overlay itself."""
    payload = request.get_json(silent=True) or {}
    image_b64 = payload.get("image", "")

    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]

    try:
        img_bytes = base64.b64decode(image_b64)
    except Exception:
        return jsonify({"error": "invalid image data"}), 400

    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "could not decode image"}), 400

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    import mediapipe as mp
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = _detector.detect(mp_image)

    if not result.hand_landmarks:
        return jsonify({"prediction": None, "points": []})

    hand_landmarks = result.hand_landmarks[0]
    points = [{"x": lm.x, "y": lm.y} for lm in hand_landmarks]

    prediction = _detect_rule_based_gesture(hand_landmarks)
    source = "rule" if prediction else None

    if prediction is None and _model is not None:
        vector = landmarks_to_feature_vector(hand_landmarks)
        expected = getattr(_model, "n_features_in_", None)
        if (expected is None or len(vector) == expected) and is_valid_feature_vector(vector):
            prediction = str(_model.predict(np.array([vector]))[0])
            source = "model"

    return jsonify({"prediction": prediction, "source": source, "points": points})


@app.route("/api/text-to-sign", methods=["POST"])
def text_to_sign_api():
    """Turn free text into an ordered list of sign-card tokens (words
    where a dedicated card exists, letters otherwise) for the frontend
    to step through."""
    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "")
    tokens = _tokenize(text)
    return jsonify({"tokens": tokens})


@app.route("/api/sign-card/<token>")
def sign_card(token):
    """Return the image (real asset or auto-generated placeholder) for a
    single sign token, e.g. /api/sign-card/A or /api/sign-card/HELLO."""
    token = "".join(ch for ch in token.upper() if ch.isalnum())
    if not token:
        return jsonify({"error": "invalid token"}), 400

    img_bgr = _get_or_create_card(token)
    ok, buf = cv2.imencode(".jpg", img_bgr)
    if not ok:
        return jsonify({"error": "could not render card"}), 500

    return send_file(io.BytesIO(buf.tobytes()), mimetype="image/jpeg")


if __name__ == "__main__":
    os.makedirs(SIGN_IMAGES_DIR, exist_ok=True)
    app.run(host="127.0.0.1", port=5000, debug=False)
