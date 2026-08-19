"""
text_to_sign.py

Speech/Text -> Sign: shows a sign-language card for each character (or
whole word, when available) of the input text, one after another. This
is the "complete visual reply" half of the bidirectional system
described in the project brief.

Fixes vs. the original:
  - The image folder was hardcoded to an absolute Windows path
    (D:\\SignSpeakAI\\sign_images) that doesn't exist on any machine as
    shipped, so this feature could never run. It now uses a relative
    assets/sign_images/ folder that ships with the project (or that you
    can regenerate with generate_placeholder_signs.py).
  - If an image for a character is still missing at runtime, it now
    generates a placeholder on the fly instead of just printing an error
    and silently skipping the character, so a demo never dead-ends.
  - Recognises whole words first (e.g. "HELLO"), falling back to
    letter-by-letter spelling for anything without a dedicated word
    card — matching how real sign language mixes signed words and
    finger-spelling.
  - Refactored into an importable `display_text_as_sign()` function so
    input_to_sign.py (and main.py) can reuse it instead of duplicating
    the same display loop.
"""

import os
import re
import time

import cv2

from sign_utils import SIGN_IMAGES_DIR

WINDOW_NAME = "Sign Output (ESC to skip a card)"
CARD_SECONDS = 1.5


def _get_or_create_card(token: str):
    """Return a BGR image (numpy array) for this token, generating a
    placeholder card on the fly if no asset file exists yet."""
    img_path = os.path.join(SIGN_IMAGES_DIR, f"{token}.jpg")

    if os.path.exists(img_path):
        img = cv2.imread(img_path)
        if img is not None:
            return cv2.resize(img, (700, 700))

    # Fall back to generating a placeholder on the fly.
    from generate_placeholder_signs import make_placeholder_card
    import numpy as np
    pil_img = make_placeholder_card(token)
    rgb = np.array(pil_img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _tokenize(text: str):
    """Split into whole-word tokens where a dedicated sign card exists,
    otherwise fall back to individual characters."""
    text = text.upper().strip()
    tokens = []
    for word in re.split(r"(\s+)", text):
        if word.isspace():
            tokens.append(" ")
            continue
        if not word:
            continue
        word_clean = re.sub(r"[^A-Z0-9]", "", word)
        if word_clean and os.path.exists(os.path.join(SIGN_IMAGES_DIR, f"{word_clean}.jpg")):
            tokens.append(word_clean)
        else:
            tokens.extend(list(word))
    return tokens


def display_text_as_sign(text: str, card_seconds: float = CARD_SECONDS, show_window: bool = True):
    """Show a sequence of sign cards for `text`. Returns the list of
    tokens that were actually displayed (useful for tests/headless use)."""
    tokens = _tokenize(text)
    if not tokens:
        print("Nothing to display.")
        return []

    if show_window:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 800, 800)

    shown = []
    for token in tokens:
        if token == " ":
            time.sleep(0.5)
            continue

        img = _get_or_create_card(token)
        shown.append(token)

        if show_window:
            cv2.imshow(WINDOW_NAME, img)
            start_time = time.time()
            while time.time() - start_time < card_seconds:
                if cv2.waitKey(1) & 0xFF == 27:
                    break

    if show_window:
        cv2.destroyAllWindows()

    return shown


def main():
    print("Text to Sign Started...")
    text = input("Enter text: ")
    display_text_as_sign(text)


if __name__ == "__main__":
    main()
