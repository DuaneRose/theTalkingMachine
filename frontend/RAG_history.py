import customtkinter as ctk
import json

from pathlib import Path


# -------------------------
# Colors
# -------------------------

PAGE_COLOR = "#2B1114"
SCROLL_COLOR = "#3A1519"

QUERY_CARD_COLOR = "#4A1B1D"
QUERY_BUTTON_COLOR = "#6B2526"
QUERY_HOVER_COLOR = "#813538"

RESULT_COLOR = "#3F1719"
RESULT_BUTTON_COLOR = "#5A2022"
RESULT_HOVER_COLOR = "#713033"

DETAIL_COLOR = "#2F1215"

TEXT_COLOR = "#F8E9E9"
MUTED_TEXT_COLOR = "#D8BFC0"
ACCENT_COLOR = "#F0A0A0"


# -------------------------
# File location
# -------------------------

# Project root:
# theTalkingMachine/
# ├── backEnd/
# ├── db/
# └── frontEnd/

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAG_HISTORY_FILE = (
    PROJECT_ROOT
    / "db"
    / "history"
    / "RAG_history.json"
)


class RAGHistory(ctk.CTkFrame):

    def __init__(self, parent):
        super().__init__(
            parent,
            fg_color=PAGE_COLOR,
            corner_radius=0
        )

        self.refresh_after_id = None
        self.last_file_update = None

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
            text="RAG History",
            font=("Arial", 26, "bold"),
            text_color=TEXT_COLOR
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
            fg_color=QUERY_BUTTON_COLOR,
            hover_color=QUERY_HOVER_COLOR,
            command=self.refresh_history
        )

        self.refresh_button.grid(
            row=0,
            column=1,
            sticky="e"
        )

        # -------------------------
        # Main history area
        # -------------------------

        self.history_frame = ctk.CTkScrollableFrame(
            self,
            fg_color=SCROLL_COLOR,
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

        # Load existing history
        self.refresh_history()

        # Automatically watch the JSON file
        self.auto_refresh()

    def load_history(self):
        """
        Load RAG history from RAG_history.json.

        Expected structure:

        {
            "list": [
                {
                    "query": "...",
                    "timestamp": "...",
                    "results": [...]
                }
            ]
        }
        """

        try:
            if not RAG_HISTORY_FILE.exists():
                return []

            with open(
                RAG_HISTORY_FILE,
                "r",
                encoding="utf-8"
            ) as file:
                data = json.load(file)

            # Support a top-level list
            if isinstance(data, list):
                return data

            # Support the current {"list": [...]} format
            if isinstance(data, dict):
                return (
                    data.get("list")
                    or data.get("history")
                    or data.get("queries")
                    or data.get("rag_history")
                    or []
                )

            return []

        except (
            FileNotFoundError,
            json.JSONDecodeError,
            OSError
        ):
            return []

    def refresh_history(self):
        """
        Rebuild the RAG history display.

        Newer queries appear first.
        """

        # Remove old widgets
        for widget in self.history_frame.winfo_children():
            widget.destroy()

        history = self.load_history()

        if not history:
            empty_label = ctk.CTkLabel(
                self.history_frame,
                text="No RAG history yet.",
                text_color=MUTED_TEXT_COLOR,
                font=("Arial", 16)
            )

            empty_label.grid(
                row=0,
                column=0,
                pady=40
            )

            return

        # Newest queries first
        newest_first = list(reversed(history))

        for query_index, query_record in enumerate(newest_first):
            self.create_query_card(
                query_record,
                query_index
            )

        # Keep newest query at the top
        self.after_idle(
            self.scroll_to_top
        )

    def create_query_card(self, query_record, row):
        """
        Create one expandable query section.
        """

        if not isinstance(query_record, dict):
            return

        query_text = (
            query_record.get("query")
            or query_record.get("question")
            or query_record.get("user_query")
            or "Unknown query"
        )

        timestamp = (
            query_record.get("timestamp")
            or query_record.get("time")
            or query_record.get("date")
            or ""
        )

        results = (
            query_record.get("results")
            or query_record.get("chunks")
            or query_record.get("pool")
            or query_record.get("return_chunks")
            or []
        )

        query_card = ctk.CTkFrame(
            self.history_frame,
            fg_color=QUERY_CARD_COLOR,
            corner_radius=12
        )

        query_card.grid(
            row=row,
            column=0,
            sticky="ew",
            padx=10,
            pady=8
        )

        query_card.grid_columnconfigure(
            0,
            weight=1
        )

        # Results are hidden until the query is clicked
        results_frame = ctk.CTkFrame(
            query_card,
            fg_color=RESULT_COLOR,
            corner_radius=10
        )

        results_frame.grid(
            row=2,
            column=0,
            sticky="ew",
            padx=15,
            pady=(5, 12)
        )

        results_frame.grid_columnconfigure(
            0,
            weight=1
        )

        results_frame.grid_remove()

        query_button = ctk.CTkButton(
            query_card,
            text=f"⌄  {query_text}",
            anchor="w",
            fg_color=QUERY_BUTTON_COLOR,
            hover_color=QUERY_HOVER_COLOR,
            text_color=TEXT_COLOR,
            font=("Arial", 15, "bold"),
            command=lambda: self.toggle_frame(
                results_frame,
                query_button
            )
        )

        query_button.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=10,
            pady=(10, 2)
        )

        if timestamp:
            timestamp_label = ctk.CTkLabel(
                query_card,
                text=str(timestamp),
                text_color=MUTED_TEXT_COLOR,
                anchor="w",
                font=("Arial", 11)
            )

            timestamp_label.grid(
                row=1,
                column=0,
                sticky="w",
                padx=20,
                pady=(0, 8)
            )

        if not results:
            no_results_label = ctk.CTkLabel(
                results_frame,
                text="No chunks were returned.",
                text_color=MUTED_TEXT_COLOR
            )

            no_results_label.grid(
                row=0,
                column=0,
                padx=15,
                pady=15
            )

            return

        # Keep results in their original rank order
        for result_index, result in enumerate(results):
            self.create_result_row(
                results_frame,
                result,
                result_index
            )

    def create_result_row(self, parent, result, index):
        """
        Create one expandable rank and score row.

        Chunk text is hidden until the result is clicked.
        """

        if not isinstance(result, dict):
            return

        # Preserve the stored rank
        rank = result.get(
            "rank",
            result.get(
                "position",
                index + 1
            )
        )

        score = result.get(
            "score",
            0
        )

        try:
            formatted_score = f"{float(score):.4f}"

        except (
            TypeError,
            ValueError
        ):
            formatted_score = str(score)

        chunk_text = (
            result.get("text")
            or result.get("chunk")
            or result.get("content")
            or "No chunk text available."
        )

        file_name = (
            result.get("file_name")
            or result.get("file")
            or result.get("source")
            or "Unknown file"
        )

        if isinstance(chunk_text, dict):
            chunk_text = chunk_text.get(
                "text",
                str(chunk_text)
            )

        result_frame = ctk.CTkFrame(
            parent,
            fg_color=RESULT_COLOR,
            corner_radius=8
        )

        result_frame.grid(
            row=index,
            column=0,
            sticky="ew",
            padx=10,
            pady=5
        )

        result_frame.grid_columnconfigure(
            0,
            weight=1
        )

        # Hidden chunk detail
        chunk_detail_frame = ctk.CTkFrame(
            result_frame,
            fg_color=DETAIL_COLOR,
            corner_radius=8
        )

        chunk_detail_frame.grid(
            row=1,
            column=0,
            sticky="ew",
            padx=10,
            pady=(0, 10)
        )

        chunk_detail_frame.grid_columnconfigure(
            0,
            weight=1
        )

        chunk_detail_frame.grid_remove()

        # Rank, score, and file are visible before expanding
        rank_button = ctk.CTkButton(
            result_frame,
            text=(
                f"⌄  Rank {rank}     "
                f"Score: {formatted_score}     "
                f"Source: {file_name}"
            ),
            anchor="w",
            fg_color=RESULT_BUTTON_COLOR,
            hover_color=RESULT_HOVER_COLOR,
            text_color=TEXT_COLOR,
            command=lambda: self.toggle_frame(
                chunk_detail_frame,
                rank_button
            )
        )

        rank_button.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=10,
            pady=10
        )

        # Source filename inside expanded section
        source_label = ctk.CTkLabel(
            chunk_detail_frame,
            text=f"Source file: {file_name}",
            anchor="w",
            text_color=ACCENT_COLOR,
            font=("Arial", 13, "bold")
        )

        source_label.grid(
            row=0,
            column=0,
            sticky="w",
            padx=15,
            pady=(12, 4)
        )

        # Chunk text
        chunk_label = ctk.CTkLabel(
            chunk_detail_frame,
            text=chunk_text,
            justify="left",
            anchor="w",
            wraplength=700,
            text_color=TEXT_COLOR
        )

        chunk_label.grid(
            row=1,
            column=0,
            sticky="w",
            padx=15,
            pady=(0, 15)
        )

    def toggle_frame(self, frame, button):
        """
        Expand or collapse a section.
        """

        if frame.winfo_ismapped():
            frame.grid_remove()

            current_text = button.cget("text")

            button.configure(
                text=current_text.replace(
                    "⌃",
                    "⌄"
                )
            )

        else:
            frame.grid()

            current_text = button.cget("text")

            button.configure(
                text=current_text.replace(
                    "⌄",
                    "⌃"
                )
            )

    def scroll_to_top(self):
        """
        Keep the newest queries at the top.
        """

        self.history_frame._parent_canvas.yview_moveto(
            0.0
        )

    def auto_refresh(self):
        """
        Refresh only when RAG_history.json changes.
        """

        try:
            current_update = (
                RAG_HISTORY_FILE.stat().st_mtime_ns
            )

        except FileNotFoundError:
            current_update = None

        if current_update != self.last_file_update:
            self.last_file_update = current_update
            self.refresh_history()

        self.refresh_after_id = self.after(
            500,
            self.auto_refresh
        )

    def destroy(self):
        """
        Stop automatic refreshing when leaving the page.
        """

        if self.refresh_after_id is not None:
            self.after_cancel(
                self.refresh_after_id
            )

            self.refresh_after_id = None

        super().destroy()