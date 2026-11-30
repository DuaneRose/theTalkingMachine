import tkinter as tk
import customtkinter as ctk
import sounddevice as sd
import numpy as np
import queue


class LivingMicrophone(ctk.CTkFrame):

    def __init__(
        self,
        master,
        sample_rate=6000, #44100
        block_size=1024
    ):
        super().__init__(
            master,
            fg_color="#111827",
            corner_radius=20
        )

        self.sample_rate = sample_rate
        self.block_size = block_size

        # Adjust these to control the visual response
        self.voice_sensitivity = 8
        self.color_sensitivity = 3

        self.audio_queue = queue.Queue(maxsize=2)
        self.microphone_stream = None
        self.after_id = None

        self.display_samples = np.zeros(200)

        self.canvas = tk.Canvas(
            self,
            background="#111827",
            highlightthickness=0
        )

        self.canvas.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=20
        )

    def start(self):
        """
        Start listening to the microphone.
        """
        if self.microphone_stream is not None:
            return

        self.microphone_stream = sd.InputStream(
            callback=self.microphone_callback,
            channels=1,
            samplerate=self.sample_rate,
            blocksize=self.block_size
        )

        self.microphone_stream.start()

        self.update_visual()

    def microphone_callback(self, indata, frames, time, status):
        """
        Receives microphone data.

        This runs on a separate audio thread, so do not update
        the GUI directly from here.
        """
        samples = indata[:, 0].copy()

        try:
            self.audio_queue.put_nowait(samples)
        except queue.Full:
            pass

    def update_visual(self):
        """
        Runs on the CustomTkinter GUI thread.
        """
        newest_samples = None

        try:
            # Always use the newest available audio block
            while True:
                newest_samples = self.audio_queue.get_nowait()

        except queue.Empty:
            pass

        if newest_samples is not None:
            self.draw_voice_line(newest_samples)

        self.after_id = self.after(
            25,
            self.update_visual
        )

    def get_color_for_level(self, level):
        """
        Quiet: cyan
        Medium: purple
        Loud: orange
        """

        level = max(0.0, min(level, 1.0))

        # Begin changing from cyan to purple earlier
        if level < 0.35:
            ratio = level / 0.35

            start_color = np.array([34, 211, 238])   # Cyan
            end_color = np.array([168, 85, 247])     # Purple

        else:
            ratio = (level - 0.35) / 0.65

            start_color = np.array([168, 85, 247])   # Purple
            end_color = np.array([249, 115, 22])     # Orange

        color = start_color + (
            end_color - start_color
        ) * ratio

        color = color.astype(int)