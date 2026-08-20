"""
rag_core
========
Pacote com a lógica de negócio do Assistente Virtual de Leitura de PDFs (RAG),
independente de interface. Usado tanto pela interface web (app.py) quanto
pela interface de linha de comando (cli.py).

Módulos:
    config        Constantes e o template de prompt usado no RAG.
    pdf_loader    Leitura e extração de texto de arquivos PDF.
    text_splitter Divisão do texto em chunks (trechos) para indexação.
    models        Construção dos objetos de LLM e de embeddings (OpenAI/Ollama).
    rag_chain     Montagem da cadeia de recuperação + geração (RAG) do LangChain.
"""

from .config import PROMPT_TEMPLATE
from .pdf_loader import load_pdfs
from .text_splitter import split_docs
from .models import get_embeddings, get_llm
from .rag_chain import build_rag_chain

__all__ = [
    "PROMPT_TEMPLATE",
    "load_pdfs",
    "split_docs",
    "get_embeddings",
    "get_llm",
    "build_rag_chain",
]

__version__ = "1.0.0"
