"""
sign_utils.py
Shared helpers used across the SignSpeakAI scripts:

  - project paths (so every script works no matter what folder you run it from)
  - a single, consistent way to create the MediaPipe HandLandmarker
  - a single, consistent way to turn a detected hand into a feature vector
  - a thread-safe text-to-speech worker (fixes the pyttsx3 crash in the
    original predict_sign.py / final_system.py, which called
    engine.say()/runAndWait() from a new thread every single frame)

Every other script imports from here instead of re-implementing (and
re-breaking) the same logic.
"""

import os
import queue
import threading

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_TASK_PATH = os.path.join(PROJECT_ROOT, "hand_landmarker.task")
MODEL_PKL_PATH = os.path.join(PROJECT_ROOT, "model.pkl")
DATASET_LANDMARKS_DIR = os.path.join(PROJECT_ROOT, "dataset_landmarks")
DATASET_IMAGES_DIR = os.path.join(PROJECT_ROOT, "dataset_images")
SIGN_IMAGES_DIR = os.path.join(PROJECT_ROOT, "assets", "sign_images")

# Number of (x, y) pairs MediaPipe Hands returns per hand.
NUM_HAND_LANDMARKS = 21
NUM_FEATURES = NUM_HAND_LANDMARKS * 2  # x, y per landmark


# ---------------------------------------------------------------------------
# Hand landmark detector (new MediaPipe Tasks API, used consistently
# everywhere instead of mixing the old mp.solutions.hands API in some
# scripts and the new Tasks API in others, which is what the original
# project did)
# ---------------------------------------------------------------------------
def create_hand_landmarker(num_hands: int = 1, model_path: str = MODEL_TASK_PATH):
    """Create a MediaPipe HandLandmarker in VIDEO mode for real-time webcam use.
    Call detector.detect_for_video(mp_image, timestamp_ms) with this one."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Hand landmark model not found at '{model_path}'. "
            "Make sure hand_landmarker.task ships with the project."
        )
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
    )
    return vision.HandLandmarker.create_from_options(options)


def create_hand_landmarker_for_images(num_hands: int = 1, model_path: str = MODEL_TASK_PATH):
    """Create a MediaPipe HandLandmarker in IMAGE mode for processing a
    folder of still photos. Call detector.detect(mp_image) with this one."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Hand landmark model not found at '{model_path}'. "
            "Make sure hand_landmarker.task ships with the project."
        )
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=num_hands,
    )
    return vision.HandLandmarker.create_from_options(options)


def landmarks_to_feature_vector(hand_landmarks):
    """Flatten a single hand's landmarks into a fixed-length [x0,y0,x1,y1,...] vector."""
    data = []
    for lm in hand_landmarks:
        data.append(lm.x)
        data.append(lm.y)
    return data


def is_valid_feature_vector(vector, expected_len: int = NUM_FEATURES) -> bool:
    return len(vector) == expected_len


# ---------------------------------------------------------------------------
# Thread-safe Text-to-Speech
# ---------------------------------------------------------------------------
class TTSWorker:
    """
    A single background thread that owns one pyttsx3 engine and speaks
    items pulled off a queue, one at a time.

    The original scripts did `threading.Thread(target=speak,...).start()`
    every time the prediction changed, and speak() called
    `pyttsx3.init()` / `engine.say()` / `engine.runAndWait()` from
    whichever thread happened to be running. pyttsx3 is NOT safe to use
    concurrently from multiple threads, and this reliably crashes with
    `RuntimeError: run loop already started` after a few sign changes.

    This class fixes that: only one thread ever touches the pyttsx3
    engine, and callers just enqueue strings.
    """

    def __init__(self, rate: int = 160):
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._rate = rate
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            import pyttsx3
        except ImportError:
            print("⚠️  pyttsx3 not installed — voice output is disabled. "
                  "Install it with: pip install pyttsx3")
            return

        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self._rate)
        except Exception as e:
            print(f"⚠️  Could not initialize text-to-speech engine: {e}")
            return

        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if text is None:
                break
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print(f"⚠️  TTS error: {e}")

    def speak(self, text: str):
        """Non-blocking: queue text to be spoken by the worker thread."""
        if text:
            self._queue.put(text)

    def stop(self):
        self._stop_event.set()
        self._queue.put(None)
        self._thread.join(timeout=2)


# ---------------------------------------------------------------------------
# Camera helper
# ---------------------------------------------------------------------------
def open_camera(index: int = 0):
    import cv2
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {index}. "
            "Check that a webcam is connected and not in use by another app."
        )
    return cap
