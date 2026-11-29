import json
import os
import threading
from pathlib import Path

from ollama import chat


context_lock = threading.RLock()
summary_in_progress = False


CONTEXT_FILE = (
    Path(__file__).resolve()
    .parent
    .parent
    / "db"
    / "history"
    / "context.json"
)


DEFAULT_CONTEXT = {
    "conversation": [],
    "summary": ""
}


def read_context_unlocked():
    """
    Only call this while context_lock is active.
    """

    try:
        if (
            not CONTEXT_FILE.exists()
            or CONTEXT_FILE.stat().st_size == 0
        ):
            return DEFAULT_CONTEXT.copy()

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
        json.JSONDecodeError,
        OSError
    ):
        print(
            "Warning: context.json was invalid. "
            "Resetting context."
        )

        return DEFAULT_CONTEXT.copy()


def write_context_unlocked(context_data):
    """
    Safely write context.json using a temporary file.
    """

    temporary_file = CONTEXT_FILE.with_suffix(
        ".tmp"
    )

    with open(
        temporary_file,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            context_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Replaces the old file only after writing finishes
    os.replace(
        temporary_file,
        CONTEXT_FILE
    )


def get_context():
    with context_lock:
        return read_context_unlocked()


def add_context(new_context):
    global summary_in_progress

    with context_lock:
        context_data = read_context_unlocked()

        context_data["conversation"].append(
            new_context
        )

        should_summarize = (
            len(context_data["conversation"]) >= 15
        )

        write_context_unlocked(
            context_data
        )

        # Do not start multiple summary threads
        if (
            should_summarize
            and not summary_in_progress
        ):
            summary_in_progress = True

            summary_thread = threading.Thread(
                target=summary_worker,
                daemon=True
            )

            summary_thread.start()


def clear_context():
    with context_lock:
        write_context_unlocked(
            DEFAULT_CONTEXT.copy()
        )


def summary_worker():
    global summary_in_progress

    try:
        summarize_context()

    finally:
        with context_lock:
            summary_in_progress = False


def summarize_context():
    """
    Read the conversation safely, ask Ollama for a summary,
    then safely write the updated context.
    """

    # Read a snapshot while protected
    with context_lock:
        context_data = read_context_unlocked()

        turns_to_summarize = list(
            context_data["conversation"]
        )

        previous_summary = context_data.get(
            "summary",
            ""
        )

        original_turn_count = len(
            turns_to_summarize
        )

    summary_response = chat(
        model="qwen3:4b-instruct",
        messages=[
            {
                "role": "system",
                "content": (
                    "You extract literal facts from a conversation. "
                    "Write only what was explicitly said, using "
                    "neutral third-person statements. Do not "
                    "interpret intent, emotional state, goals, "
                    "or themes. Do not use abstract language like "
                    "'energy', 'process', 'performance', or "
                    "'protecting' anything unless the user used "
                    "that exact word.\n\n"
                    "Example of BAD: "
                    "'The user is working through feelings about "
                    "productivity and self-worth.'\n"
                    "Example of GOOD: "
                    "'The user said they plan to work on their "
                    "project and will use a timer.'\n\n"
                    "4-7 plain sentences maximum. "
                    "No headers and no lists."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Previous memory: "
                    f"{previous_summary or '(none yet)'}\n\n"
                    f"New turns to fold in:\n"
                    f"{turns_to_summarize}\n\n"
                    "Write the updated memory note."
                )
            }
        ]
    )

    new_summary = summary_response[
        "message"
    ]["content"]

    # Re-read the newest version before writing
    with context_lock:
        latest_context = read_context_unlocked()

        latest_conversation = latest_context[
            "conversation"
        ]

        # Preserve any conversations added while Ollama
        # was generating the summary
        new_turns = latest_conversation[
            original_turn_count:
        ]

        latest_context["conversation"] = (
            turns_to_summarize[-6:]
            + new_turns
        )

        latest_context["summary"] = new_summary

        write_context_unlocked(
            latest_context
        )

    return "Context summarized and saved."