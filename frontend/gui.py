import customtkinter as ctk

from visuallize_voice import LivingMicrophone
from manage_files import ManageFiles
from chat_history import ChatHistory
from RAG_history import RAGHistory


class MainGUI(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("Talking Machine")
        self.geometry("1000x700")
        self.minsize(800, 500)
        self.maxsize(1600, 1000)

        self.is_muted = False

        # Main window layout
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # Header
        self.header_frame = ctk.CTkFrame(
            self,
            height=85,
            corner_radius=0,
            fg_color="#1F2937"
        )

        self.header_frame.grid(
            row=0,
            column=0,
            sticky="ew"
        )

        self.header_frame.grid_propagate(False)

        self.header_frame.grid_columnconfigure(
            0,
            weight=1
        )

        # Left-side navigation
        self.navigation_frame = ctk.CTkFrame(
            self.header_frame,
            fg_color="transparent"
        )

        self.navigation_frame.grid(
            row=0,
            column=0,
            sticky="w",
            padx=20,
            pady=15
        )

        self.visualize_button = ctk.CTkButton(
            self.navigation_frame,
            text="Visualize Voice",
            command=self.show_visualize_voice,
            fg_color="#2563EB",
            hover_color="#1D4ED8"
        )

        self.visualize_button.pack(
            side="left",
            padx=5
        )

        self.manage_files_button = ctk.CTkButton(
            self.navigation_frame,
            text="Manage Files",
            command=self.show_manage_files,
            fg_color="#15803D",
            hover_color="#166534"
        )

        self.manage_files_button.pack(
            side="left",
            padx=5
        )

        self.chat_history_button = ctk.CTkButton(
            self.navigation_frame,
            text="Chat History",
            command=self.show_chat_history,
            fg_color="#9333EA",
            hover_color="#7E22CE"
        )

        self.chat_history_button.pack(
            side="left",
            padx=5
        )

        self.rag_history_button = ctk.CTkButton(
            self.navigation_frame,
            text="RAG History",
            command=self.show_rag_history,
            fg_color="#C2410C",
            hover_color="#9A3412"
        )

        self.rag_history_button.pack(
            side="left",
            padx=5
        )

        # Right-side controls
        self.control_frame = ctk.CTkFrame(
            self.header_frame,
            fg_color="transparent"
        )

        self.control_frame.grid(
            row=0,
            column=1,
            sticky="e",
            padx=20,
            pady=15
        )

        self.mute_button = ctk.CTkButton(
            self.control_frame,
            text="Mute",
            width=90,
            command=self.toggle_mute,
            fg_color="#374151",
            hover_color="#4B5563"
        )

        self.mute_button.pack(
            side="left",
            padx=5
        )

        self.exit_button = ctk.CTkButton(
            self.control_frame,
            text="Exit",
            width=90,
            command=self.destroy,
            fg_color="#DC2626",
            hover_color="#991B1B"
        )

        self.exit_button.pack(
            side="left",
            padx=5
        )

        # Content area
        self.content_frame = ctk.CTkFrame(
            self,
            corner_radius=0,
            fg_color="#111827"
        )

        self.content_frame.grid(
            row=1,
            column=0,
            sticky="nsew"
        )

        self.content_frame.grid_rowconfigure(
            0,
            weight=1
        )

        self.content_frame.grid_columnconfigure(
            0,
            weight=1
        )

        self.create_pages()

        # Visualize Voice is the default page
        self.show_visualize_voice()

    def create_pages(self):

        self.visualize_voice_page = LivingMicrophone(
            self.content_frame
        )

        self.manage_files_page = ManageFiles(
            self.content_frame
        )

        self.chat_history_page = ChatHistory(
            self.content_frame
        )

        self.rag_history_page = RAGHistory(
            self.content_frame
        )

        self.pages = [
            self.visualize_voice_page,
            self.manage_files_page,
            self.chat_history_page,
            self.rag_history_page
        ]

        for page in self.pages:
            page.grid(
                row=0,
                column=0,
                sticky="nsew"
            )

        self.visualize_voice_page.start()

    def hide_all_pages(self):
        for page in self.pages:
            page.lower()

    def show_visualize_voice(self):
        self.hide_all_pages()
        self.visualize_voice_page.lift()

    def show_manage_files(self):
        self.hide_all_pages()
        self.manage_files_page.lift()

    def show_chat_history(self):
        self.hide_all_pages()
        self.chat_history_page.lift()

        self.chat_history_page.schedule_scroll_to_bottom()

    def show_rag_history(self):
        self.hide_all_pages()
        self.rag_history_page.lift()

    def toggle_mute(self):
        self.is_muted = not self.is_muted

        if self.is_muted:
            # Completely stop microphone input
            self.visualize_voice_page.stop()

            self.mute_button.configure(
                text="Muted",
                fg_color="#DC2626",
                hover_color="#991B1B"
            )

        else:
            # Start microphone input again
            self.visualize_voice_page.start()

            self.mute_button.configure(
                text="Mute",
                fg_color="#374151",
                hover_color="#4B5563"
            )

if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    app = MainGUI()
    app.mainloop()