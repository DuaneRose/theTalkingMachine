import threading
import queue
import time
import sys

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)

sys.path.insert(
    0,
    str(PROJECT_ROOT / "frontEnd")
)


import stt

from tts import text_to_audio
from stt import capture_loop, transcribe_loop, warmup
from pool import get_query, delete_query
from brain import communicate
from print_color import print_green

done = False

text_q = queue.Queue()


def communicate_with_llm():
    """
    Pull completed user queries, send them to the LLM,
    and place response sentences into the TTS queue.
    """

    while not done:
        current_query = get_query()

        if current_query != "":
            delete_query()

            buffer = ""

            for token in communicate(current_query):
                print_green(token)

                buffer += token

                if buffer.endswith(
                    (".", "?", "!", "\n")
                ):
                    text_q.put(
                        buffer.strip()
                    )

                    buffer = ""

            if buffer.strip():
                text_q.put(
                    buffer.strip()
                )

        else:
            # Prevent this thread from spinning constantly
            time.sleep(0.05)


def tts_worker():
    """
    Pull completed response text and send it to Piper.
    """

    while not done:
        if not text_q.empty():
            text = text_q.get()

            try:
                text_to_audio(
                    text,
                    play=True
                )

            finally:
                text_q.task_done()

        else:
            time.sleep(0.05)


def start_backend():
    """
    Start all backend worker threads.
    """

    global done

    print("Starting backend. Please wait.")

    warmup()

    # If the user closed the GUI while Whisper was loading,
    # do not start the backend afterward.
    if done:
        return

    capture_thread = threading.Thread(
        target=capture_loop,
        name="capture_thread",
        daemon=True
    )

    transcribe_thread = threading.Thread(
        target=transcribe_loop,
        name="transcribe_thread",
        daemon=True
    )

    communicate_thread = threading.Thread(
        target=communicate_with_llm,
        name="communicate_thread",
        daemon=True
    )

    tts_thread = threading.Thread(
        target=tts_worker,
        name="tts_thread",
        daemon=True
    )

    capture_thread.start()
    transcribe_thread.start()
    communicate_thread.start()
    tts_thread.start()

    print("Backend threads started.")

    text_to_audio(
        "Hello, I am your AI assistant. How can I help you today?",
        play=True
    )


def main():
    global done

    # This import no longer opens a second GUI because
    # gui.py now has an if __name__ == "__main__" guard.
    from frontEnd.gui import MainGUI

    app = MainGUI()

    def close_application():
        global done

        print("Shutting down...")

        # Stop BT.py worker loops
        done = True

        # Stop the loops defined inside stt.py
        stt.done = True

        # Stop the GUI microphone visualizer
        app.destroy()

        #turn off audio buss

    # Handle the macOS window close button
    app.protocol(
        "WM_DELETE_WINDOW",
        close_application
    )

    # Make the GUI Exit button use the same shutdown function
    app.exit_button.configure(
        command=close_application
    )

    # Start backend without blocking Tkinter
    backend_thread = threading.Thread(
        target=start_backend,
        name="backend_startup",
        daemon=True
    )

    backend_thread.start()

    # Tkinter must own the main thread
    app.mainloop()


if __name__ == "__main__":
    main()