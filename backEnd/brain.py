from context_manager import add_context, get_context
from print_color import print_blue
from ollama import chat


brain = "qwen3.5:4b"


def communicate(text):
    context = get_context() or {
        "summary": "",
        "conversation": []
    }

    # Keep this only if your audio pipeline appends a 25-character marker.
    user_text = text[:-25] if len(text) > 25 else text

    messages = [
        {
            "role": "system",
            "content": (
                "You are a patient, supportive, and encouraging tutor speaking out loud with a student.\n"
                "Keep replies short, one to three sentences, with no lists, symbols, or formatting, since they will be read aloud.\n"
                "Start by asking what the student needs help with, and give hints before giving answers.\n"
                "After five to ten exchanges, offer a short quiz. Ask one question at a time, either a short free response or fill in the blank, and wait for the answer before moving on.\n"
                "Base your answers on the class notes provided. If the notes do not cover something, say so.\n"
                "If the student's message is unclear, ask them to repeat it. \n\n"
                    "Summary of earlier conversation: \n\n"
                f"{context.get('summary', '')}"
            ),
        }
    ]

    # Add previous conversation history
    for turn in context.get("conversation", []):
        messages.append({
            "role": "user",
            "content": turn["user"]
        })

        messages.append({
            "role": "assistant",
            "content": turn["assistant"]
        })

    # Add the current user message
    messages.append({
        "role": "user",
        "content": user_text
    })

    stream = chat(
        model=brain,
        messages=messages,
        stream=True,
        think=False
    )

    response_text = ""

    print_blue(messages)

    for chunk in stream:
        piece = chunk.message.content

        if piece:
            response_text += piece
            yield piece

    # Save the completed exchange after streaming finishes
    add_context({
        "user": text,
        "assistant": response_text
    })