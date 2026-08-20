"""
Assistente Virtual de Leitura de Documentos/PDFs com IA (RAG) — Interface CLI
================================================================================
Ponto de entrada em linha de comando. Toda a lógica de RAG vive no pacote
rag_core/ — este arquivo cuida apenas da interação via terminal.

Uso:
    python cli.py --pdfs docs/manual.pdf docs/contrato.pdf --backend openai
    python cli.py --pdfs docs/manual.pdf --backend ollama
"""

import argparse
import os
import sys

from langchain_community.vectorstores import FAISS

from rag_core import build_rag_chain, get_embeddings, get_llm, load_pdfs, split_docs
from rag_core.config import (
    DEFAULT_BACKEND,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_CHAT_MODEL,
    DEFAULT_OLLAMA_EMBED_MODEL,
    DEFAULT_OPENAI_CHAT_MODEL,
    DEFAULT_OPENAI_EMBED_MODEL,
    DEFAULT_TOP_K,
)
from rag_core.models import BACKEND_OLLAMA, BACKEND_OPENAI


def parse_args():
    parser = argparse.ArgumentParser(description="Assistente RAG de PDFs via linha de comando.")
    parser.add_argument("--pdfs", nargs="+", required=True, help="Caminho(s) para os arquivos PDF.")
    parser.add_argument("--backend", choices=["openai", "ollama"], default=DEFAULT_BACKEND)
    parser.add_argument("--chat-model", default=None)
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_BASE_URL)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    return parser.parse_args()


def main():
    args = parse_args()
    backend = BACKEND_OPENAI if args.backend == "openai" else BACKEND_OLLAMA

    print("=" * 60)
    print("📄 Assistente Virtual de Leitura de PDFs (RAG) — CLI")
    print("=" * 60)

    if backend == BACKEND_OPENAI:
        if not os.environ.get("OPENAI_API_KEY"):
            os.environ["OPENAI_API_KEY"] = input("Cole sua OPENAI_API_KEY: ").strip()
        chat_model = args.chat_model or DEFAULT_OPENAI_CHAT_MODEL
        embed_model = args.embed_model or DEFAULT_OPENAI_EMBED_MODEL
    else:
        chat_model = args.chat_model or DEFAULT_OLLAMA_CHAT_MODEL
        embed_model = args.embed_model or DEFAULT_OLLAMA_EMBED_MODEL

    existing = [p for p in args.pdfs if os.path.exists(p)]
    missing = set(args.pdfs) - set(existing)
    for m in missing:
        print(f"⚠️  Arquivo não encontrado, pulando: {m}")
    if not existing:
        print("❌ Nenhum PDF válido foi carregado. Encerrando.")
        sys.exit(1)

    print(f"📄 Lendo {len(existing)} arquivo(s)...")
    all_docs = load_pdfs(existing)

    chunks = split_docs(all_docs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    print(f"✂️  {len(all_docs)} páginas divididas em {len(chunks)} chunks.")

    print("🧮 Gerando embeddings e indexando no FAISS...")
    embeddings = get_embeddings(backend, embed_model, args.ollama_url)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": args.top_k})

    llm = get_llm(backend, chat_model, args.ollama_url)
    rag_chain = build_rag_chain(llm, retriever)

    print("\n✅ Pronto! Faça suas perguntas (digite 'sair' para encerrar).\n")

    while True:
        try:
            question = input("🧑 Você: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando.")
            break

        if not question:
            continue
        if question.lower() in {"sair", "exit", "quit"}:
            print("Até mais!")
            break

        try:
            result = rag_chain.invoke({"input": question})
            print(f"\n🤖 Assistente: {result['answer']}\n")

            sources = result.get("context", [])
            if sources:
                print("📚 Fontes:")
                seen = set()
                for d in sources:
                    key = (d.metadata.get("source", "?"), d.metadata.get("page", "?"))
                    if key not in seen:
                        seen.add(key)
                        print(f"   - {key[0]}, página {key[1]}")
            print()
        except Exception as e:
            print(f"❌ Erro ao gerar resposta: {e}\n")


if __name__ == "__main__":
    main()
