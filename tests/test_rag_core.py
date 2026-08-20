"""
Testes unitários básicos do pacote rag_core.

Não fazem chamadas de rede/API — testam apenas a lógica pura (chunking,
tratamento de erros, montagem de objetos), então rodam offline e de graça.

Como rodar:
    pip install pytest
    pytest tests/
"""

import os
import sys

import pytest
from langchain_core.documents import Document

# Garante que o pacote rag_core (na raiz do projeto) é encontrado ao rodar
# os testes de dentro da pasta tests/.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_core.pdf_loader import load_pdfs
from rag_core.text_splitter import split_docs
from rag_core.models import get_embeddings, get_llm
from rag_core import config as rag_config


def test_settings_json_is_loaded():
    # Confirma que os valores públicos de config.py vieram do
    # config/settings.json (não dos fallbacks embutidos), checando um
    # valor que só existe no JSON do repositório.
    assert rag_config.DEFAULT_OPENAI_CHAT_MODEL == "gpt-4o-mini"
    assert rag_config.DEFAULT_CHUNK_SIZE == 1000
    assert rag_config.DEFAULT_TOP_K == 4


def test_split_docs_respects_chunk_size():
    long_text = "Lorem ipsum dolor sit amet. " * 200  # texto bem longo
    docs = [Document(page_content=long_text, metadata={"source": "teste.pdf", "page": 0})]

    chunks = split_docs(docs, chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 1
    for c in chunks:
        # RecursiveCharacterTextSplitter pode passar um pouco do limite em
        # separadores específicos, mas não deve disparar muito.
        assert len(c.page_content) <= 260


def test_split_docs_preserves_metadata():
    docs = [Document(page_content="conteúdo de teste", metadata={"source": "arquivo.pdf", "page": 3})]
    chunks = split_docs(docs, chunk_size=100, chunk_overlap=0)

    assert len(chunks) == 1
    assert chunks[0].metadata["source"] == "arquivo.pdf"
    assert chunks[0].metadata["page"] == 3


def test_load_pdfs_raises_for_missing_file():
    with pytest.raises(FileNotFoundError):
        load_pdfs(["/caminho/que/nao/existe.pdf"])


def test_get_embeddings_rejects_unknown_backend():
    with pytest.raises(ValueError):
        get_embeddings("backend_invalido", "algum-modelo")


def test_get_llm_rejects_unknown_backend():
    with pytest.raises(ValueError):
        get_llm("backend_invalido", "algum-modelo")


def test_get_embeddings_openai_builds_without_network_call():
    # Só verifica que o objeto é construído (não faz nenhuma chamada de API).
    os.environ.setdefault("OPENAI_API_KEY", "sk-teste-fake-para-instanciar-o-cliente")
    embeddings = get_embeddings("openai", "text-embedding-3-small")
    assert embeddings is not None


def test_get_llm_ollama_builds_without_network_call():
    llm = get_llm("ollama", "llama3.1", ollama_base_url="http://localhost:11434")
    assert llm is not None
