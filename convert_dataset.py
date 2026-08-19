"""
convert_dataset.py

Optional alternate data pipeline: if you already have a folder of
photos organised as dataset_images/<LABEL>/*.jpg (instead of, or in
addition to, live webcam capture via collect_data.py), this converts
every photo into a landmark .txt file under dataset_landmarks/<LABEL>/,
ready for train_model.py.

Fixes vs. the original:
  - Uses IMAGE running mode correctly (was silently fine before, but is
    now made explicit and shared via sign_utils so it can't drift out of
    sync with the other scripts).
  - Skips unreadable / hand-less images with a clear log line instead of
    just going quiet.
  - Reports a per-label and total summary at the end.
  - Uses a running counter that also considers files already present, so
    re-running the script on new photos doesn't overwrite older samples.
"""

import os

import cv2
import mediapipe as mp

from sign_utils import (
    DATASET_IMAGES_DIR,
    DATASET_LANDMARKS_DIR,
    create_hand_landmarker_for_images,
    is_valid_feature_vector,
    landmarks_to_feature_vector,
)


def convert(input_path: str = DATASET_IMAGES_DIR, output_path: str = DATASET_LANDMARKS_DIR):
    if not os.path.isdir(input_path):
        raise FileNotFoundError(
            f"'{input_path}' does not exist. Create it and add subfolders per "
            f"label (e.g. dataset_images/A/*.jpg) before running this script."
        )

    detector = create_hand_landmarker_for_images(num_hands=1)
    os.makedirs(output_path, exist_ok=True)

    total_saved = 0
    total_skipped = 0

    for label in sorted(os.listdir(input_path)):
        label_path = os.path.join(input_path, label)
        if not os.path.isdir(label_path):
            continue

        save_folder = os.path.join(output_path, label)
        os.makedirs(save_folder, exist_ok=True)
        count = len([f for f in os.listdir(save_folder) if f.endswith(".txt")])
        label_saved = 0

        print(f"Processing '{label}'...")

        for img_name in sorted(os.listdir(label_path)):
            img_path = os.path.join(label_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                print(f"  ⚠️  Skipping unreadable file: {img_name}")
                total_skipped += 1
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            result = detector.detect(mp_image)

            if not result.hand_landmarks:
                print(f"  ⚠️  No hand detected in: {img_name}")
                total_skipped += 1
                continue

            vector = landmarks_to_feature_vector(result.hand_landmarks[0])
            if not is_valid_feature_vector(vector):
                total_skipped += 1
                continue

            file_path = os.path.join(save_folder, f"{count}.txt")
            with open(file_path, "w") as f:
                f.write(",".join(map(str, vector)))
            count += 1
            label_saved += 1

        total_saved += label_saved
        print(f"  -> {label_saved} landmark files saved for '{label}'.")

    print(f"\n✅ Conversion done. {total_saved} samples saved, {total_skipped} skipped.")


if __name__ == "__main__":
    convert()
