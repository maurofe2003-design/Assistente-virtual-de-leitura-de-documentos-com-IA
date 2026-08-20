"""Montagem da cadeia de recuperação + geração (RAG) usando LangChain."""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStoreRetriever

from .config import PROMPT_TEMPLATE

# A partir do LangChain 1.0, create_stuff_documents_chain e
# create_retrieval_chain foram movidos para o pacote langchain_classic.
# Este bloco tenta o caminho novo primeiro e cai para o antigo se necessário,
# para funcionar em qualquer versão instalada (>=0.3 ou >=1.0).
try:
    from langchain_classic.chains.combine_documents import create_stuff_documents_chain
    from langchain_classic.chains import create_retrieval_chain
except ImportError:
    from langchain.chains.combine_documents import create_stuff_documents_chain
    from langchain.chains import create_retrieval_chain


def build_rag_chain(llm, retriever: VectorStoreRetriever, prompt_template: str = PROMPT_TEMPLATE):
    """Monta a chain final: retriever (busca no FAISS) -> prompt -> LLM.

    Retorna um Runnable que, ao ser invocado com {"input": pergunta},
    devolve um dict contendo:
        - "answer":  a resposta gerada pelo modelo
        - "context": a lista de Documents (chunks) usados como contexto
    """
    prompt = ChatPromptTemplate.from_template(prompt_template)
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, combine_docs_chain)
