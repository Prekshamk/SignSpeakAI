"""
input_to_sign.py

Lets the user choose Text or Voice input, then reuses
text_to_sign.display_text_as_sign() to show the sign-card sequence.

Fixes vs. the original:
  - Same hardcoded-Windows-path / missing-assets problem as
    text_to_sign.py, fixed the same way (relative assets folder +
    on-the-fly placeholder generation), by delegating to
    text_to_sign.display_text_as_sign() instead of duplicating the
    display loop with its own copy of the same bug.
  - Catches the *specific* speech-recognition exceptions
    (UnknownValueError / RequestError / microphone errors) instead of a
    bare `except:`, so real bugs don't get silently swallowed, and gives
    the user a clear next step (e.g. "check your internet connection")
    for each failure mode.
  - Falls back to typed text if no microphone is available, instead of
    crashing.
"""

import sys

from text_to_sign import display_text_as_sign


def get_text_via_voice() -> str:
    import speech_recognition as sr

    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            print("🎤 Adjusting for ambient noise... hold on.")
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            print("🎤 Speak now...")
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=8)
    except OSError:
        print("❌ No microphone found. Falling back to text input.")
        return input("Enter text: ")
    except sr.WaitTimeoutError:
        print("❌ Listening timed out — no speech detected. Falling back to text input.")
        return input("Enter text: ")

    try:
        text = recognizer.recognize_google(audio)
        print("You said:", text)
        return text
    except sr.UnknownValueError:
        print("❌ Could not understand the audio. Falling back to text input.")
        return input("Enter text: ")
    except sr.RequestError as e:
        print(f"❌ Speech recognition service error ({e}). Check your internet connection.")
        return input("Enter text: ")


def main():
    print("Input to Sign System Started...")
    print("\nChoose input method:")
    print("1. Text Input")
    print("2. Voice Input")

    choice = input("Enter 1 or 2: ").strip()

    if choice == "1":
        text = input("Enter text: ")
    elif choice == "2":
        text = get_text_via_voice()
    else:
        print("❌ Invalid choice")
        sys.exit(1)

    display_text_as_sign(text)


if __name__ == "__main__":
    main()
