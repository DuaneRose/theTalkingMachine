import ollama

#we need a light fast model this is fast we will see about quality
model = "all-minilm:33m"

def embed(text):
    response = ollama.embed(
        model=model,
        input=text
    )
    return response.embeddings