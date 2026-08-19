"""
collect_data.py

Live-capture hand-landmark samples from your webcam for ONE label at a
time and save them straight into dataset_landmarks/<LABEL>/, in the exact
same (21 landmarks * x,y) format that train_model.py expects.

BUG FIXED: the original script used the *old* `mp.solutions.hands` API
and saved samples into dataset/<label>/*.txt, a folder that nothing else
in the project ever read from. train_model.py only reads from
dataset_landmarks/, which was otherwise only populated by
convert_dataset.py. So every sample collected by the old script was
silently discarded. This version writes directly to dataset_landmarks/
using the same MediaPipe Tasks API as convert_dataset.py / predict_sign.py
/ final_system.py, so collected data actually reaches the trainer.

Usage:
    python collect_data.py --label A
    python collect_data.py --label HELLO --samples 300
"""

import argparse
import os
import time

import cv2

from sign_utils import (
    DATASET_LANDMARKS_DIR,
    create_hand_landmarker,
    is_valid_feature_vector,
    landmarks_to_feature_vector,
    open_camera,
)


def collect(label: str, num_samples: int, camera_index: int = 0):
    label = label.upper().strip()
    if not label:
        raise ValueError("Label cannot be empty.")

    save_dir = os.path.join(DATASET_LANDMARKS_DIR, label)
    os.makedirs(save_dir, exist_ok=True)
    existing = len([f for f in os.listdir(save_dir) if f.endswith(".txt")])

    detector = create_hand_landmarker(num_hands=1)
    cap = open_camera(camera_index)

    print(f"Collecting samples for '{label}'. Press ESC to stop early.")
    count = existing
    target = existing + num_samples
    frame_index = 0

    try:
        while count < target:
            success, frame = cap.read()
            if not success:
                print("⚠️  Failed to read from camera.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            import mediapipe as mp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int(time.time() * 1000)
            result = detector.detect_for_video(mp_image, timestamp_ms)
            frame_index += 1

            if result.hand_landmarks:
                hand_landmarks = result.hand_landmarks[0]
                vector = landmarks_to_feature_vector(hand_landmarks)

                if is_valid_feature_vector(vector):
                    file_path = os.path.join(save_dir, f"{count}.txt")
                    with open(file_path, "w") as f:
                        f.write(",".join(map(str, vector)))
                    count += 1

                for lm in hand_landmarks:
                    x = int(lm.x * frame.shape[1])
                    y = int(lm.y * frame.shape[0])
                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

            cv2.putText(frame, f"Label: {label}  Samples: {count}/{target}",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("Data Collection - press ESC to stop", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"✅ Done. {count - existing} new samples saved to '{save_dir}' "
          f"({count} total for this label).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect hand-sign training data.")
    parser.add_argument("--label", required=True, help="Sign label, e.g. A, HELLO")
    parser.add_argument("--samples", type=int, default=200, help="Number of samples to collect")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    args = parser.parse_args()

    collect(args.label, args.samples, args.camera)
