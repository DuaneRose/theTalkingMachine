import customtkinter as ctk
import tkinter as tk

from tkinter import filedialog, messagebox
from pathlib import Path
from shutil import copy2
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.append(str(PROJECT_ROOT))

from backEnd.RAG.update_db import add_file, delete_file


STORAGE_PATH = PROJECT_ROOT / "db" / "storage"


# Softer green palette
PAGE_GREEN = "#183B2F"
SCROLL_GREEN = "#214A3A"
ROW_GREEN = "#2A5A46"
BUTTON_GREEN = "#36735A"
BUTTON_GREEN_HOVER = "#47856A"

FILE_TEXT = "#E6F2EA"
MUTED_GREEN_TEXT = "#B8D2C1"


class ManageFiles(ctk.CTkFrame):

    def __init__(self, parent):
        super().__init__(
            parent,
            fg_color=PAGE_GREEN,
            corner_radius=0
        )

        STORAGE_PATH.mkdir(
            parents=True,
            exist_ok=True
        )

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
            text="Manage Files",
            font=("Arial", 26, "bold"),
            text_color=FILE_TEXT
        )

        self.title_label.grid(
            row=0,
            column=0,
            sticky="w"
        )

        self.add_button = ctk.CTkButton(
            self.header_frame,
            text="+ Add File",
            width=130,
            command=self.add_new_file,
            fg_color=BUTTON_GREEN,
            hover_color=BUTTON_GREEN_HOVER
        )

        self.add_button.grid(
            row=0,
            column=1,
            sticky="e"
        )

        # -------------------------
        # File list
        # -------------------------

        self.files_frame = ctk.CTkScrollableFrame(
            self,
            fg_color=SCROLL_GREEN,
            corner_radius=15
        )

        self.files_frame.grid(
            row=1,
            column=0,
            sticky="nsew",
            padx=30,
            pady=(0, 30)
        )

        self.files_frame.grid_columnconfigure(
            0,
            weight=1
        )

        self.refresh_file_list()

    def refresh_file_list(self):
        """
        Reload the files currently stored in db/storage.
        """

        for widget in self.files_frame.winfo_children():
            widget.destroy()

        files = sorted(
            [
                file_path
                for file_path in STORAGE_PATH.iterdir()
                if file_path.is_file()
            ],
            key=lambda path: path.name.lower()
        )

        if not files:
            empty_label = ctk.CTkLabel(
                self.files_frame,
                text="No files currently in storage.",
                text_color=MUTED_GREEN_TEXT,
                font=("Arial", 16)
            )

            empty_label.grid(
                row=0,
                column=0,
                padx=20,
                pady=40
            )

            return

        for index, file_path in enumerate(files):
            self.create_file_row(
                file_path,
                index
            )

    def create_file_row(self, file_path, row_number):
        """
        Create one file row with a delete button.
        """

        file_row = ctk.CTkFrame(
            self.files_frame,
            fg_color=ROW_GREEN,
            corner_radius=10
        )

        file_row.grid(
            row=row_number,
            column=0,
            sticky="ew",
            padx=10,
            pady=6
        )

        file_row.grid_columnconfigure(
            0,
            weight=1
        )

        file_label = ctk.CTkLabel(
            file_row,
            text=file_path.name,
            anchor="w",
            text_color=FILE_TEXT,
            font=("Arial", 15)
        )

        file_label.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=15,
            pady=12
        )

        delete_button = ctk.CTkButton(
            file_row,
            text="Delete",
            width=90,
            fg_color="#B85450",
            hover_color="#963F3C",
            command=lambda name=file_path.name:
                self.confirm_delete_file(name)
        )

        delete_button.grid(
            row=0,
            column=1,
            padx=15,
            pady=8
        )

    def add_new_file(self):
        """
        Select a file, copy it into storage, and process it.
        """

        selected_file = filedialog.askopenfilename(
            title="Choose a file to add",
            filetypes=[
                ("PDF files", "*.pdf"),
                ("Text files", "*.txt"),
                ("All files", "*.*")
            ]
        )

        if not selected_file:
            return

        source_path = Path(selected_file)
        destination_path = STORAGE_PATH / source_path.name

        if destination_path.exists():
            messagebox.showwarning(
                "File Already Exists",
                f"{source_path.name} is already in storage.",
                parent=self
            )
            return

        try:
            copy2(
                source_path,
                destination_path
            )

            # Pass the stored filename to add_file()
            add_file(destination_path.name)

            self.refresh_file_list()

            messagebox.showinfo(
                "File Added",
                f"{destination_path.name} was added successfully.",
                parent=self
            )

        except Exception as error:
            if destination_path.exists():
                destination_path.unlink()

            messagebox.showerror(
                "Add File Error",
                str(error),
                parent=self
            )

    def confirm_delete_file(self, file_name):
        """
        Ask for confirmation before deleting.
        """

        should_delete = messagebox.askyesno(
            "Confirm Delete",
            f"Are you sure you want to delete '{file_name}'?",
            parent=self
        )

        if should_delete:
            self.delete_stored_file(file_name)

    def delete_stored_file(self, file_name):
        """
        Remove the file's chunks and physical file.
        """

        file_path = STORAGE_PATH / file_name

        try:
            # Remove the file from the vector database
            delete_file(file_name)

            # Remove the actual file from storage
            if file_path.exists():
                file_path.unlink()

            self.refresh_file_list()

            messagebox.showinfo(
                "File Deleted",
                f"{file_name} was deleted successfully.",
                parent=self
            )

        except Exception as error:
            messagebox.showerror(
                "Delete File Error",
                str(error),
                parent=self
            )