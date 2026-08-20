"""Construção dos objetos de LLM (chat) e embeddings, para os dois backends
suportados: OpenAI (API paga) e Ollama (modelos locais/open-source)."""

from .config import DEFAULT_OLLAMA_BASE_URL

BACKEND_OPENAI = "openai"
BACKEND_OLLAMA = "ollama"


def get_embeddings(
    backend: str,
    embed_model_name: str,
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
):
    """Retorna um objeto de embeddings do LangChain para o backend escolhido."""
    if backend == BACKEND_OPENAI:
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=embed_model_name)

    if backend == BACKEND_OLLAMA:
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=embed_model_name, base_url=ollama_base_url)

    raise ValueError(f"Backend desconhecido: {backend!r}. Use 'openai' ou 'ollama'.")


def get_llm(
    backend: str,
    chat_model_name: str,
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
    temperature: float = 0.0,
):
    """Retorna um objeto de chat model (LLM) do LangChain para o backend escolhido."""
    if backend == BACKEND_OPENAI:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=chat_model_name, temperature=temperature)

    if backend == BACKEND_OLLAMA:
        from langchain_ollama import ChatOllama
        return ChatOllama(model=chat_model_name, base_url=ollama_base_url, temperature=temperature)

    raise ValueError(f"Backend desconhecido: {backend!r}. Use 'openai' ou 'ollama'.")
