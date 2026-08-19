"""
main.py

A simple command-line menu tying together the offline scripts, for
anyone who prefers a terminal workflow over the web app in app.py.

    python main.py
"""

import subprocess
import sys

MENU = """
=====================================
   SignSpeak AI — Command Center
=====================================
1. Sign -> Text & Audio            (predict_sign.py)
2. Sign -> Text & Audio (+ rules)  (final_system.py)
3. Voice/Text -> Sign               (input_to_sign.py)
4. Collect training data            (collect_data.py)
5. Convert an image dataset         (convert_dataset.py)
6. Train the model                  (train_model.py)
7. Generate placeholder sign cards  (generate_placeholder_signs.py)
8. Launch the web app                (app.py)
0. Exit
"""


def run(script, *args):
    subprocess.run([sys.executable, script, *args])


def main():
    while True:
        print(MENU)
        choice = input("Choose an option: ").strip()

        if choice == "1":
            run("predict_sign.py")
        elif choice == "2":
            run("final_system.py")
        elif choice == "3":
            run("input_to_sign.py")
        elif choice == "4":
            label = input("Label to collect (e.g. A, HELLO): ").strip()
            if label:
                run("collect_data.py", "--label", label)
        elif choice == "5":
            run("convert_dataset.py")
        elif choice == "6":
            run("train_model.py")
        elif choice == "7":
            run("generate_placeholder_signs.py")
        elif choice == "8":
            run("app.py")
        elif choice == "0":
            print("Goodbye!")
            break
        else:
            print("Invalid choice, try again.")


if __name__ == "__main__":
    main()
