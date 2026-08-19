"""
final_system.py

Combines a fast rule-based gesture detector (Hello / Stop / Yes / No / OK)
with the trained ML model as a fallback for everything else, then speaks
and displays whatever is recognised. This is the Sign -> Text / Sign ->
Audio half of the bidirectional system described in the project brief.

Fixes vs. the original: same TTS thread-safety, camera-open check, and
landmark-validation fixes as predict_sign.py (see sign_utils.py for
details), plus the model is now optional: if model.pkl hasn't been
trained yet, the rule-based gestures still work instead of the whole
script crashing on joblib.load().
"""

import sys
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np

from sign_utils import (
    MODEL_PKL_PATH,
    TTSWorker,
    create_hand_landmarker,
    is_valid_feature_vector,
    landmarks_to_feature_vector,
    open_camera,
)


def load_model_if_available():
    try:
        model = joblib.load(MODEL_PKL_PATH)
        print(f"✅ Loaded trained model from '{MODEL_PKL_PATH}'.")
        return model
    except FileNotFoundError:
        print("ℹ️  No trained model found — running with rule-based gestures only. "
              "Train one with train_model.py for full-alphabet recognition.")
        return None


def detect_gesture(hand):
    """Simple rule-based finger-up/down check for a handful of common signs."""
    fingers = []

    # Thumb: compare x of tip (4) vs joint (3) — works for a mirrored/selfie camera
    fingers.append(1 if hand[4].x < hand[3].x else 0)

    # Other four fingers: tip above its PIP joint means "up"
    tips = [8, 12, 16, 20]
    for tip in tips:
        fingers.append(1 if hand[tip].y < hand[tip - 2].y else 0)

    gestures = {
        (0, 0, 0, 0, 0): "Hello",
        (1, 1, 1, 1, 1): "Stop",
        (1, 0, 0, 0, 0): "Yes",
        (0, 1, 1, 0, 0): "No",
        (1, 1, 0, 0, 1): "OK",
    }
    return gestures.get(tuple(fingers))


def main():
    print("Final SignSpeak AI Started...")

    model = load_model_if_available()
    expected_features = getattr(model, "n_features_in_", None) if model else None

    tts = TTSWorker()
    detector = create_hand_landmarker(num_hands=1)

    try:
        cap = open_camera(0)
    except RuntimeError as e:
        print(f"❌ {e}")
        sys.exit(1)

    last_spoken = ""

    try:
        while True:
            success, img = cap.read()
            if not success:
                print("⚠️  Failed to read from camera. Stopping.")
                break

            img = cv2.flip(img, 1)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            timestamp_ms = int(time.time() * 1000)
            result = detector.detect_for_video(mp_image, timestamp_ms)

            prediction = None

            if result.hand_landmarks:
                hand_landmarks = result.hand_landmarks[0]

                # Step 1: fast rule-based gesture
                prediction = detect_gesture(hand_landmarks)

                # Step 2: fall back to the trained ML model
                if prediction is None and model is not None:
                    data = landmarks_to_feature_vector(hand_landmarks)
                    if (expected_features is None or len(data) == expected_features) \
                            and is_valid_feature_vector(data):
                        X = np.array([data])
                        prediction = model.predict(X)[0]

                if prediction:
                    if prediction != last_spoken:
                        tts.speak(str(prediction))
                        last_spoken = prediction

                    cv2.putText(img, str(prediction), (10, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

                for point in hand_landmarks:
                    x = int(point.x * img.shape[1])
                    y = int(point.y * img.shape[0])
                    cv2.circle(img, (x, y), 5, (0, 255, 0), -1)

            if not prediction:
                last_spoken = ""

            cv2.imshow("Final SignSpeak AI (ESC to quit)", img)

            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tts.stop()


if __name__ == "__main__":
    main()
