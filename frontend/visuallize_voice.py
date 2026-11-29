import tkinter as tk
import customtkinter as ctk
import sounddevice as sd
import numpy as np
import queue


class LivingMicrophone(ctk.CTkFrame):

    def __init__(
        self,
        master,
        sample_rate=44100,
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

        return "#{:02x}{:02x}{:02x}".format(
            color[0],
            color[1],
            color[2]
        )

    def draw_voice_line(self, samples):
        """
        Draw the microphone waveform.
        """
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()

        if width <= 1 or height <= 1:
            return

        center_y = height / 2
        max_amplitude = height * 0.38

        # More points create a smoother waveform
        point_count = max(
            100,
            int(width / 4)
        )

        # Reduce audio data to the number of visual points
        positions = np.linspace(
            0,
            len(samples) - 1,
            point_count
        ).astype(int)

        waveform = samples[positions]

        # Increase sensitivity to quieter voices
        waveform = np.tanh(
            waveform * self.voice_sensitivity
        )

        # Smooth the waveform while keeping it responsive
        if len(self.display_samples) != len(waveform):
            self.display_samples = np.zeros(len(waveform))

        self.display_samples = (
            self.display_samples * 0.55
            + waveform * 0.45
        )

        y_values = (
            center_y
            - self.display_samples * max_amplitude
        )

        x_values = np.linspace(
            0,
            width,
            len(y_values)
        )

        # Remove the previous waveform
        self.canvas.delete("voice_line")
        self.canvas.delete("voice_glow")

        # Draw each section individually
        for index in range(len(x_values) - 1):

            x1 = x_values[index]
            y1 = y_values[index]

            x2 = x_values[index + 1]
            y2 = y_values[index + 1]

            # Calculate this section's local volume
            segment_height = (
                abs(y1 - center_y)
                + abs(y2 - center_y)
            ) / 2

            # Make color changes happen sooner
            level = (
                segment_height
                / max_amplitude
                * self.color_sensitivity
            )

            level = min(level, 1.0)

            color = self.get_color_for_level(level)

            # Keep the main line thinner
            main_width = max(
                1,
                int(1 + level * 2.5)
            )

            # Keep a smaller glow around the line
            glow_width = int(
                main_width + 3 + level * 3
            )

            # Draw glow
            self.canvas.create_line(
                x1,
                y1,
                x2,
                y2,
                fill=color,
                width=glow_width,
                capstyle=tk.ROUND,
                tags="voice_glow"
            )

            # Draw main waveform
            self.canvas.create_line(
                x1,
                y1,
                x2,
                y2,
                fill=color,
                width=main_width,
                capstyle=tk.ROUND,
                tags="voice_line"
            )

    def stop(self):
        """
        Stop listening to the microphone.
        """
        if self.after_id is not None:
            self.after_cancel(self.after_id)
            self.after_id = None

        if self.microphone_stream is not None:
            self.microphone_stream.stop()
            self.microphone_stream.close()
            self.microphone_stream = None

        # Clear any old audio waiting in the queue
        try:
            while True:
                self.audio_queue.get_nowait()
        except queue.Empty:
            pass

    def destroy(self):
        """
        Stop the microphone before closing the widget.
        """
        self.stop()
        super().destroy()