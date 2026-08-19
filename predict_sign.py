"""
predict_sign.py

Real-time Sign -> Text + Sign -> Audio: reads your webcam, detects a hand,
classifies the gesture with the trained model, shows the predicted label
on screen and speaks it out loud when it changes. Covers the first two of
the three core functionalities described in the project brief.

Fixes vs. the original:
  - Uses a thread-safe TTSWorker (see sign_utils.py) instead of spawning
    a fresh pyttsx3 engine on a new thread every frame, which crashed
    with "RuntimeError: run loop already started" after a few sign
    changes.
  - Checks the camera actually opened before entering the loop.
  - Loads the model with a clear error message if model.pkl is missing
    (instead of an opaque FileNotFoundError from joblib).
  - Validates the landmark vector length before calling model.predict,
    so a partially-visible hand can't crash the app.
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


def main():
    print("AI Sign Recognition Started...")

    try:
        model = joblib.load(MODEL_PKL_PATH)
    except FileNotFoundError:
        print(f"❌ No trained model found at '{MODEL_PKL_PATH}'.")
        print("   Run collect_data.py to gather samples, then train_model.py to train one.")
        sys.exit(1)

    expected_features = getattr(model, "n_features_in_", None)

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

            if result.hand_landmarks:
                hand_landmarks = result.hand_landmarks[0]
                data = landmarks_to_feature_vector(hand_landmarks)

                if expected_features is not None and len(data) != expected_features:
                    prediction = None
                elif not is_valid_feature_vector(data):
                    prediction = None
                else:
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
            else:
                last_spoken = ""

            cv2.imshow("AI Sign Recognition (ESC to quit)", img)

            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tts.stop()


if __name__ == "__main__":
    main()
