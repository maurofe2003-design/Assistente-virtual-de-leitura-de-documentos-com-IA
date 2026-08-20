"""Leitura e extração de texto de arquivos PDF."""

import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdfs(files) -> list[Document]:
    """Carrega um ou mais PDFs e retorna uma lista de Documents (1 por página).

    Aceita dois tipos de entrada, podendo ser misturados na mesma lista:
      - Caminhos de arquivo (str ou os.PathLike) — usado pela CLI.
      - Objetos de upload do Streamlit (com .read() e .name) — usado pela
        interface web e pelo recurso de anexo do chat_input.

    Cada Document recebe metadata['source'] (nome do arquivo) e
    metadata['page'] (número da página), preenchidos automaticamente pelo
    PyPDFLoader.
    """
    all_docs: list[Document] = []

    for f in files:
        if isinstance(f, (str, os.PathLike)):
            path = str(f)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Arquivo não encontrado: {path}")
            display_name = os.path.basename(path)
            docs = PyPDFLoader(path).load()
        else:
            # Objeto tipo "arquivo enviado" (Streamlit UploadedFile ou similar)
            display_name = getattr(f, "name", "documento.pdf")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(f.read())
                tmp_path = tmp.name
            try:
                docs = PyPDFLoader(tmp_path).load()
            finally:
                os.unlink(tmp_path)

        for d in docs:
            d.metadata["source"] = display_name
        all_docs.extend(docs)

    return all_docs
