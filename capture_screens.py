# capture_screens.py
from pathlib import Path
import pyautogui
import time
import webbrowser

BASE = Path("screenshots")
BASE.mkdir(exist_ok=True)

def capture_desktop():
    img = pyautogui.screenshot()
    out = BASE / "desktop.png"
    img.save(out)
    print(f"Saved desktop screenshot to {out}")

def capture_webpage(url: str):
    webbrowser.open(url)
    print("Opening browser...")
    time.sleep(5)  # give browser time to render
    img = pyautogui.screenshot()
    out = BASE / "webpage.png"
    img.save(out)
    print(f"Saved webpage screenshot to {out}")

if __name__ == "__main__":
    capture_desktop()
    capture_webpage("https://www.google.com")
