"""
generate_placeholder_signs.py

The original project referenced a `sign_images` folder full of hand-sign
photos (D:\\SignSpeakAI\\sign_images) that was never included in the repo,
so the "Speech/Text -> Sign" feature could not run at all out of the box.

This script generates simple, clearly-labelled placeholder sign cards
(one image per letter A-Z, digit 0-9, and a handful of common words) into
assets/sign_images/, so text_to_sign.py / input_to_sign.py work
immediately after cloning the repo.

Swap these out later for real sign-language photos/illustrations —
just keep the same filenames (e.g. "A.jpg", "HELLO.jpg") and everything
else keeps working unchanged.
"""

import os
import string

from PIL import Image, ImageDraw, ImageFont

from sign_utils import SIGN_IMAGES_DIR

CANVAS_SIZE = (700, 700)
BG_COLOR = (25, 28, 38)
CARD_COLOR = (40, 44, 58)
TEXT_COLOR = (240, 240, 245)
ACCENT_COLOR = (90, 170, 255)

WORDS = ["HELLO", "STOP", "YES", "NO", "OK", "THANKYOU", "PLEASE", "HELP"]


def _load_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def make_placeholder_card(label: str) -> Image.Image:
    img = Image.new("RGB", CANVAS_SIZE, BG_COLOR)
    draw = ImageDraw.Draw(img)

    margin = 40
    draw.rounded_rectangle(
        [margin, margin, CANVAS_SIZE[0] - margin, CANVAS_SIZE[1] - margin],
        radius=30,
        fill=CARD_COLOR,
        outline=ACCENT_COLOR,
        width=6,
    )

    # A simple stylised "hand" glyph so it reads as a sign card, not just text
    cx, cy = CANVAS_SIZE[0] // 2, CANVAS_SIZE[1] // 2 - 60
    draw.ellipse([cx - 70, cy - 70, cx + 70, cy + 70], outline=ACCENT_COLOR, width=4)

    font_size = 160 if len(label) <= 2 else max(50, 160 - 10 * len(label))
    font = _load_font(font_size)

    bbox = draw.textbbox((0, 0), label, font=font)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(
        (cx - text_w / 2, cy - text_h / 2),
        label,
        font=font,
        fill=TEXT_COLOR,
    )

    caption_font = _load_font(28)
    caption = "SIGN"
    cap_bbox = draw.textbbox((0, 0), caption, font=caption_font)
    cap_w = cap_bbox[2] - cap_bbox[0]
    draw.text(
        (CANVAS_SIZE[0] / 2 - cap_w / 2, CANVAS_SIZE[1] - margin - 60),
        caption,
        font=caption_font,
        fill=ACCENT_COLOR,
    )
    return img


def generate_all(output_dir: str = SIGN_IMAGES_DIR, overwrite: bool = False):
    os.makedirs(output_dir, exist_ok=True)

    labels = list(string.ascii_uppercase) + list(string.digits) + WORDS
    created, skipped = 0, 0

    for label in labels:
        out_path = os.path.join(output_dir, f"{label}.jpg")
        if os.path.exists(out_path) and not overwrite:
            skipped += 1
            continue
        img = make_placeholder_card(label)
        img.save(out_path, quality=90)
        created += 1

    print(f"✅ Placeholder sign cards ready in '{output_dir}' "
          f"({created} created, {skipped} already existed).")


if __name__ == "__main__":
    generate_all()
