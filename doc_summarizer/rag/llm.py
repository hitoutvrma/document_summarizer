from langchain_ollama import ChatOllama


SUPPORTED_MODELS = {
    "qwen": "qwen2.5:7b",
    "llama": "llama3.1:8b",
    "mistral": "mistral:7b"
}


def get_llm(model_name: str):

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return ChatOllama(
        model=SUPPORTED_MODELS[model_name],
        temperature=0
    )