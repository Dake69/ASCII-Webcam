import time
import threading
import queue
import numpy as np
import cv2
import sounddevice as sd
import os


SR = 44100
FRAME_MS = 20
FRAME_SAMPLES = int(SR * FRAME_MS / 1000)

PEAK_THRESHOLD = 0.10
MIN_PEAK_SEPARATION = 0.25
DOUBLE_CLAP_MAX_INTERVAL = 1.2

clap_q = queue.Queue()
toggle_ascii = threading.Event()
running = True

last_peak_time = 0
first_clap_time = None

ASCII_CHARS = " .:-=+*#%@"
CONSOLE_WIDTH = 110
FPS = 20

def clear_console():
    os.system('cls' if os.name == 'nt' else 'clear')

def frame_to_ascii(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    new_w = CONSOLE_WIDTH
    new_h = int((h / w) * new_w * 0.45)
    gray = cv2.resize(gray, (new_w, new_h))
    norm = gray / 255
    idx = (norm * (len(ASCII_CHARS) - 1)).astype(int)
    ascii_lines = ["".join(ASCII_CHARS[i] for i in row) for row in idx]
    return "\n".join(ascii_lines)

def audio_callback(indata, frames, time_info, status):
    global last_peak_time, first_clap_time

    mono = indata.mean(axis=1)
    amp = float(np.max(np.abs(mono)))
    now = time.time()

    print(f"amp={amp:.3f}", end="\r")

    if amp > PEAK_THRESHOLD and (now - last_peak_time) > MIN_PEAK_SEPARATION:
        last_peak_time = now
        if first_clap_time is None:
            first_clap_time = now
            print("\n👏 First clap")
        else:
            if now - first_clap_time <= DOUBLE_CLAP_MAX_INTERVAL:
                print("\n👏👏 DOUBLE CLAP DETECTED!")
                clap_q.put(True)
            else:
                print("\n⏱ Too slow, resetting")
            first_clap_time = None

def clap_handler():
    while running:
        try:
            clap_q.get(timeout=0.1)
            toggle()
        except queue.Empty:
            pass

def toggle(source="CLAP"):
    if toggle_ascii.is_set():
        toggle_ascii.clear()
        print(f"[{source}] → NORMAL MODE")
    else:
        toggle_ascii.set()
        print(f"[{source}] → ASCII MODE")

def main():
    global running
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Ошибка: камера не найдена!")
        return

    threading.Thread(target=clap_handler, daemon=True).start()

    print("\n✅ Готово!")
    print("Двойной хлопок → переключение")
    print("Пробел → переключение")
    print("Q → выход\n")

    try:
        with sd.InputStream(channels=1, samplerate=SR,
                            blocksize=FRAME_SAMPLES,
                            callback=audio_callback):
            last = time.time()
            while running:
                ret, frame = cap.read()
                if not ret:
                    continue

                key = cv2.waitKey(1) & 0xFF
                if key == ord(' '):
                    toggle("KEY")
                if key == ord('q'):
                    break

                if toggle_ascii.is_set():
                    if time.time() - last >= 1 / FPS:
                        last = time.time()
                        ascii_img = frame_to_ascii(frame)
                        clear_console()
                        print(ascii_img)
                        print("\n[ASCII MODE] ПРОБЕЛ или двойной хлопок")
                else:
                    cv2.imshow("Camera (SPACE / Double Clap)", frame)

    except KeyboardInterrupt:
        pass

    running = False
    cap.release()
    cv2.destroyAllWindows()
    print("Завершение.")


if __name__ == "__main__":
    main()
