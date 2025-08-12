"""
Voice-triggered webcam capture:
Saves an image when you say the word "capture".

Requirements:
 - opencv-python
 - SpeechRecognition
 - PyAudio (or an alternative microphone backend)
"""

import cv2
import speech_recognition as sr
import threading
import time
from datetime import datetime
import os

# --- Settings ---
WAKE_WORD = "capture"           # the voice command to listen for
OUTPUT_DIR = "captures"         # where images will be saved
CAM_INDEX = 0                   # webcam device index (0 is default)
SHOW_PREVIEW = True             # show a preview window

os.makedirs(OUTPUT_DIR, exist_ok=True)

# shared variable for latest webcam frame
latest_frame = None
frame_lock = threading.Lock()
captured_count = 0

def webcam_loop():
    """Continuously read frames from the webcam and optionally show preview."""
    global latest_frame
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("ERROR: Could not open webcam. Check CAM_INDEX or permissions.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("WARNING: Failed to read frame from webcam.")
            time.sleep(0.1)
            continue

        # update shared latest frame
        with frame_lock:
            latest_frame = frame.copy()

        if SHOW_PREVIEW:
            cv2.imshow("Preview - press q to quit", frame)
            # exit on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

def save_latest_frame():
    """Save the most recent frame to disk with timestamp."""
    global captured_count
    with frame_lock:
        frame = None if latest_frame is None else latest_frame.copy()
    if frame is None:
        print("No frame available to capture (webcam not ready).")
        return False

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(OUTPUT_DIR, f"capture_{ts}.jpg")
    cv2.imwrite(filename, frame)
    captured_count += 1
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Saved {filename}")
    return True

# --- Speech recognition callback ---
recognizer = sr.Recognizer()
mic = None
try:
    mic = sr.Microphone()  # may raise OSError if no microphone found
except Exception as e:
    print("ERROR: Could not access microphone:", e)
    print("Make sure microphone is connected and PyAudio is installed.")
    raise SystemExit(1)

def audio_callback(recognizer_obj, audio):
    """
    Called by listen_in_background when audio is captured.
    We try to recognize and check for wake word.
    """
    try:
        # Using Google Web Speech API (requires internet)
        text = recognizer_obj.recognize_google(audio)
        text = text.lower()
        print("Heard:", text)
        if WAKE_WORD in text.split():
            # found the exact word in the phrase
            print("Wake word detected! Capturing image...")
            save_latest_frame()
    except sr.UnknownValueError:
        # speech not understood
        pass
    except sr.RequestError as e:
        print("Speech recognition request failed; check your internet connection. Error:", e)

def main():
    # Start webcam thread
    t = threading.Thread(target=webcam_loop, daemon=True)
    t.start()

    # Warm microphone and adjust for ambient noise
    with mic as source:
        print("Adjusting for ambient noise, please be quiet for 1-2 seconds...")
        recognizer.adjust_for_ambient_noise(source, duration=1.5)
        print("Listening in background for the wake word ('capture')...")

    # start listening in background; audio_callback will be called on each phrase
    stop_listening = recognizer.listen_in_background(mic, audio_callback, phrase_time_limit=4)

    try:
        # keep main thread alive (webcam preview is interactive)
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        # stop background listening
        stop_listening(wait_for_stop=False)
        print(f"Total images captured during session: {captured_count}")

if __name__ == "__main__":
    main()
