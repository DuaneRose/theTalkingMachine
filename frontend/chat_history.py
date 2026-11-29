import customtkinter as ctk
import json

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONTEXT_FILE = (
    PROJECT_ROOT
    / "db"
    / "history"
    / "context.json"
)


# Softer purple palette
PAGE_PURPLE = "#33243F"
HISTORY_PURPLE = "#443052"
SUMMARY_PURPLE = "#514064"

USER_BUBBLE = "#4F6B96"
ASSISTANT_BUBBLE = "#5A5064"

CHAT_TEXT = "#F1ECF4"
MUTED_PURPLE_TEXT = "#C8BBD0"
SUMMARY_ACCENT = "#D6B7E5"


class ChatHistory(ctk.CTkFrame):

    def __init__(self, parent):
        super().__init__(
            parent,
            fg_color=PAGE_PURPLE,
            corner_radius=0
        )

        self.refresh_after_id = None
        self.scroll_after_id = None
        self.last_context_update = None

        self.grid_rowconfigure(
            1,
            weight=1
        )

        self.grid_columnconfigure(
            0,
            weight=1
        )

        # -------------------------
        # Header
        # -------------------------

        self.header_frame = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        self.header_frame.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=30,
            pady=(25, 15)
        )

        self.header_frame.grid_columnconfigure(
            0,
            weight=1
        )

        self.title_label = ctk.CTkLabel(
            self.header_frame,
            text="Chat History",
            font=("Arial", 26, "bold"),
            text_color=CHAT_TEXT
        )

        self.title_label.grid(
            row=0,
            column=0,
            sticky="w"
        )

        self.refresh_button = ctk.CTkButton(
            self.header_frame,
            text="Refresh",
            width=100,
            fg_color=USER_BUBBLE,
            hover_color="#607DAA",
            command=self.refresh_history
        )

        self.refresh_button.grid(
            row=0,
            column=1,
            sticky="e"
        )

        # -------------------------
        # Chat history area
        # -------------------------

        self.history_frame = ctk.CTkScrollableFrame(
            self,
            fg_color=HISTORY_PURPLE,
            corner_radius=15
        )

        self.history_frame.grid(
            row=1,
            column=0,
            sticky="nsew",
            padx=30,
            pady=(0, 30)
        )

        self.history_frame.grid_columnconfigure(
            0,
            weight=1
        )

        self.bind_mousewheel(
            self.history_frame
        )

        self.refresh_history()
        self.auto_refresh()

    def load_context(self):
        """
        Load context.json.
        """

        try:
            if not CONTEXT_FILE.exists():
                return {
                    "conversation": [],
                    "summary": ""
                }

            with open(
                CONTEXT_FILE,
                "r",
                encoding="utf-8"
            ) as file:
                context_data = json.load(file)

            context_data.setdefault(
                "conversation",
                []
            )

            context_data.setdefault(
                "summary",
                ""
            )

            return context_data

        except (
            FileNotFoundError,
            json.JSONDecodeError,
            OSError
        ):
            return {
                "conversation": [],
                "summary": ""
            }

    def refresh_history(self):
        """
        Rebuild the chat history display.
        """

        for widget in self.history_frame.winfo_children():
            widget.destroy()

        context_data = self.load_context()

        summary = context_data.get(
            "summary",
            ""
        )

        conversation = context_data.get(
            "conversation",
            []
        )

        if not conversation:
            empty_label = ctk.CTkLabel(
                self.history_frame,
                text="No conversation history yet.",
                text_color=MUTED_PURPLE_TEXT,
                font=("Arial", 16)
            )

            empty_label.grid(
                row=0,
                column=0,
                pady=40
            )

            self.create_summary_section(
                summary,
                row=1
            )

            self.bind_mousewheel(
                self.history_frame
            )

            self.schedule_scroll_to_bottom()

            return

        for index, turn in enumerate(conversation):

            user_message = turn.get(
                "user",
                ""
            )

            assistant_message = turn.get(
                "assistant",
                ""
            )

            self.create_message(
                message=user_message,
                role="user",
                row=index * 2
            )

            self.create_message(
                message=assistant_message,
                role="assistant",
                row=index * 2 + 1
            )

        # Keep the summary at the bottom
        summary_row = len(conversation) * 2

        self.create_summary_section(
            summary,
            row=summary_row
        )

        # Rebind scrolling to the new child widgets
        self.bind_mousewheel(
            self.history_frame
        )

        # Wait for Tkinter to calculate the new scroll region
        self.schedule_scroll_to_bottom()

    def create_summary_section(self, summary, row):
        """
        Display the summary at the bottom.
        """

        summary_frame = ctk.CTkFrame(
            self.history_frame,
            fg_color=SUMMARY_PURPLE,
            corner_radius=12
        )

        summary_frame.grid(
            row=row,
            column=0,
            sticky="ew",
            padx=10,
            pady=(20, 10)
        )

        summary_frame.grid_columnconfigure(
            0,
            weight=1
        )

        summary_title = ctk.CTkLabel(
            summary_frame,
            text="Conversation Summary",
            font=("Arial", 16, "bold"),
            text_color=SUMMARY_ACCENT
        )

        summary_title.grid(
            row=0,
            column=0,
            sticky="w",
            padx=15,
            pady=(12, 4)
        )

        if not summary:
            summary = "No summary has been created yet."

        summary_label = ctk.CTkLabel(
            summary_frame,
            text=summary,
            justify="left",
            anchor="w",
            wraplength=700,
            text_color=MUTED_PURPLE_TEXT
        )

        summary_label.grid(
            row=1,
            column=0,
            sticky="w",
            padx=15,
            pady=(0, 12)
        )

    def create_message(self, message, role, row):
        """
        Create one user or assistant message bubble.
        """

        if not message:
            return

        message_row = ctk.CTkFrame(
            self.history_frame,
            fg_color="transparent"
        )

        message_row.grid(
            row=row,
            column=0,
            sticky="ew",
            padx=10,
            pady=5
        )

        message_row.grid_columnconfigure(
            0,
            weight=1
        )

        if role == "user":
            bubble_color = USER_BUBBLE
            label_text = "You"
            alignment = "e"

        else:
            bubble_color = ASSISTANT_BUBBLE
            label_text = "Assistant"
            alignment = "w"

        bubble = ctk.CTkFrame(
            message_row,
            fg_color=bubble_color,
            corner_radius=15
        )

        bubble.grid(
            row=0,
            column=0,
            sticky=alignment,
            padx=5
        )

        speaker_label = ctk.CTkLabel(
            bubble,
            text=label_text,
            font=("Arial", 13, "bold"),
            text_color=CHAT_TEXT
        )

        speaker_label.pack(
            anchor="w",
            padx=15,
            pady=(10, 2)
        )

        message_label = ctk.CTkLabel(
            bubble,
            text=message,
            justify="left",
            anchor="w",
            wraplength=650,
            text_color=CHAT_TEXT
        )

        message_label.pack(
            anchor="w",
            padx=15,
            pady=(0, 12)
        )

    def bind_mousewheel(self, widget):
        """
        Bind mouse-wheel scrolling to this widget and
        every child inside it.
        """

        widget.bind(
            "<MouseWheel>",
            self.on_mousewheel
        )

        # Linux scrolling
        widget.bind(
            "<Button-4>",
            self.on_mousewheel
        )

        widget.bind(
            "<Button-5>",
            self.on_mousewheel
        )

        for child in widget.winfo_children():
            self.bind_mousewheel(child)

    def on_mousewheel(self, event):
        """
        Scroll the chat history with the mouse wheel.
        """

        canvas = self.history_frame._parent_canvas

        event_number = getattr(
            event,
            "num",
            None
        )

        # Linux
        if event_number == 4:
            canvas.yview_scroll(
                -3,
                "units"
            )

        elif event_number == 5:
            canvas.yview_scroll(
                3,
                "units"
            )

        # macOS and Windows
        else:
            delta = getattr(
                event,
                "delta",
                0
            )

            if delta > 0:
                direction = -3
            else:
                direction = 3

            canvas.yview_scroll(
                direction,
                "units"
            )

        return "break"

    def schedule_scroll_to_bottom(self):
        """
        Wait until Tkinter calculates the scroll region,
        then move to the newest content.
        """

        if self.scroll_after_id is not None:
            self.after_cancel(
                self.scroll_after_id
            )

        self.scroll_after_id = self.after(
            150,
            self.scroll_to_bottom
        )

    def scroll_to_bottom(self):
        """
        Scroll to the newest message and summary.
        """

        self.update_idletasks()
        self.history_frame.update_idletasks()

        canvas = self.history_frame._parent_canvas
        canvas.update_idletasks()

        canvas.yview_moveto(
            1.0
        )

        self.scroll_after_id = None

    def auto_refresh(self):
        """
        Refresh only when context.json changes.
        """

        try:
            current_update = (
                CONTEXT_FILE.stat().st_mtime_ns
            )

        except FileNotFoundError:
            current_update = None

        if current_update != self.last_context_update:
            self.last_context_update = current_update
            self.refresh_history()

        self.refresh_after_id = self.after(
            500,
            self.auto_refresh
        )

    def destroy(self):
        """
        Stop automatic refreshing and pending scrolling.
        """

        if self.refresh_after_id is not None:
            self.after_cancel(
                self.refresh_after_id
            )

            self.refresh_after_id = None

        if self.scroll_after_id is not None:
            self.after_cancel(
                self.scroll_after_id
            )

            self.scroll_after_id = None

        super().destroy()