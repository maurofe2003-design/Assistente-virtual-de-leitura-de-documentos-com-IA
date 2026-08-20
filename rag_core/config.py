"""Constantes e configurações compartilhadas do projeto.

Os valores padrão (modelos, tamanho de chunk, top-k etc.) são carregados de
config/settings.json, permitindo alterá-los sem tocar em código Python.
Se o arquivo não existir ou algum campo estiver ausente, valores de
segurança embutidos abaixo são usados no lugar.
"""

import json
import os

_SETTINGS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "settings.json"
)

# ----------------------------------------------------------------------
# Valores de segurança (usados se settings.json faltar ou estiver incompleto)
# ----------------------------------------------------------------------
_FALLBACK = {
    "openai": {
        "chat_model": "gpt-4o-mini",
        "embed_model": "text-embedding-3-small",
    },
    "ollama": {
        "chat_model": "llama3.1",
        "embed_model": "nomic-embed-text",
        "base_url": "http://localhost:11434",
    },
    "chunking": {
        "chunk_size": 1000,
        "chunk_overlap": 150,
    },
    "retrieval": {
        "top_k": 4,
    },
    "default_backend": "openai",
}


def _load_settings() -> dict:
    try:
        with open(_SETTINGS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return _FALLBACK

    # Mescla superficialmente com o fallback, garantindo que campos ausentes
    # no JSON do usuário não quebrem a aplicação.
    merged = {}
    for section, defaults in _FALLBACK.items():
        if isinstance(defaults, dict):
            merged[section] = {**defaults, **data.get(section, {})}
        else:
            merged[section] = data.get(section, defaults)
    return merged


_settings = _load_settings()

# ----------------------------------------------------------------------
# Valores públicos, prontos para importar (mesma interface de antes)
# ----------------------------------------------------------------------
DEFAULT_OPENAI_CHAT_MODEL = _settings["openai"]["chat_model"]
DEFAULT_OPENAI_EMBED_MODEL = _settings["openai"]["embed_model"]

DEFAULT_OLLAMA_CHAT_MODEL = _settings["ollama"]["chat_model"]
DEFAULT_OLLAMA_EMBED_MODEL = _settings["ollama"]["embed_model"]
DEFAULT_OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", _settings["ollama"]["base_url"])

DEFAULT_CHUNK_SIZE = _settings["chunking"]["chunk_size"]
DEFAULT_CHUNK_OVERLAP = _settings["chunking"]["chunk_overlap"]
DEFAULT_TOP_K = _settings["retrieval"]["top_k"]

DEFAULT_BACKEND = _settings["default_backend"]

# ----------------------------------------------------------------------
# Prompt usado para instruir o LLM a responder apenas com base no contexto
# recuperado dos documentos (reduz alucinação).
# ----------------------------------------------------------------------
PROMPT_TEMPLATE = """Você é um assistente que responde perguntas EXCLUSIVAMENTE com base
no contexto fornecido abaixo, extraído de documentos PDF enviados pelo usuário.

Regras:
- Se a resposta não estiver no contexto, diga claramente que não encontrou
  essa informação nos documentos. Não invente informações.
- Responda em português, de forma clara e objetiva.
- Quando possível, indique de qual documento/página veio a informação.

Contexto:
{context}

Pergunta: {input}

Resposta:"""
