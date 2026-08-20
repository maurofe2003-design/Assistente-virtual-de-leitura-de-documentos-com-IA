"""Divisão do texto extraído dos PDFs em chunks menores para indexação."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE


def split_docs(
    docs: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Divide uma lista de Documents em chunks menores, preservando metadata
    (source, page) em cada pedaço gerado.

    O overlap entre chunks evita cortar frases/ideias importantes exatamente
    na fronteira entre um trecho e o próximo.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)
