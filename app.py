"""
Assistente Virtual de Leitura de Documentos/PDFs com IA (RAG) — Interface Web
================================================================================
Ponto de entrada da interface Streamlit. Toda a lógica de RAG (leitura de
PDF, chunking, embeddings, montagem da chain) vive no pacote rag_core/ —
este arquivo cuida apenas da apresentação (UI) e do fluxo da tela.

Como rodar:
    pip install -r requirements.txt
    streamlit run app.py
"""

import os
import time

import streamlit as st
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

# ============================================================================
# Configuração da página
# ============================================================================
st.set_page_config(
    page_title="Assistente RAG de PDFs",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# CSS customizado — tema "mesa de leitura": tinta escura + pergaminho
# ============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

    :root {
        --ink: #0E1420;
        --ink-2: #141B2B;
        --ink-3: #1B2436;
        --paper: #F3ECD9;
        --paper-line: rgba(43, 36, 23, 0.14);
        --gold: #C99A4B;
        --gold-soft: rgba(201, 154, 75, 0.35);
        --teal: #4C8B82;
        --text-on-ink: #E9E3D2;
        --text-on-ink-dim: #A6AABF;
        --text-on-paper: #2B2417;
        --text-on-paper-dim: #5B5340;
        --success: #4C9A6B;
    }

    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
    .stApp { background: var(--ink); }
    h1, h2, h3, .display-font { font-family: 'Fraunces', serif; }

    .hero {
        position: relative;
        background: linear-gradient(180deg, var(--ink-2) 0%, var(--ink) 100%);
        border: 1px solid rgba(233, 227, 210, 0.08);
        border-radius: 4px;
        padding: 2.6rem 2.8rem;
        margin-bottom: 1.6rem;
        overflow: hidden;
    }
    .hero-eyebrow {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem; letter-spacing: 0.16em; text-transform: uppercase;
        color: var(--gold); margin-bottom: 0.9rem;
        display: flex; align-items: center; gap: 0.5rem;
    }
    .hero-eyebrow::before { content: ""; width: 26px; height: 1px; background: var(--gold); display: inline-block; }
    .hero-title {
        font-family: 'Fraunces', serif; font-weight: 600; font-size: 2.5rem; line-height: 1.1;
        color: var(--text-on-ink); margin: 0 0 0.7rem 0; letter-spacing: -0.01em;
    }
    .hero-title em { font-style: italic; color: var(--gold); }
    .hero-subtitle { font-size: 1rem; color: var(--text-on-ink-dim); max-width: 560px; line-height: 1.55; margin: 0 0 1.4rem 0; }
    .hero-meta { display: flex; gap: 1.6rem; flex-wrap: wrap; font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; color: var(--text-on-ink-dim); }
    .hero-meta span b { color: var(--gold); font-weight: 600; }

    .scan-track { position: absolute; top: 0; left: 0; right: 0; bottom: 0; pointer-events: none; overflow: hidden; }
    .scan-line {
        position: absolute; left: 0; right: 0; height: 2px;
        background: linear-gradient(90deg, transparent, var(--gold) 20%, var(--gold) 80%, transparent);
        opacity: 0.55; box-shadow: 0 0 16px 2px var(--gold-soft);
        animation: scan-sweep 5s ease-in-out infinite;
    }
    @keyframes scan-sweep {
        0% { top: 6%; opacity: 0; } 8% { opacity: 0.55; }
        50% { top: 94%; opacity: 0.55; } 58% { opacity: 0; } 100% { top: 94%; opacity: 0; }
    }
    @media (prefers-reduced-motion: reduce) { .scan-line { animation: none; display: none; } }

    section[data-testid="stSidebar"] { background: var(--ink-2); border-right: 1px solid rgba(233, 227, 210, 0.08); }
    section[data-testid="stSidebar"] .stMarkdown h2, section[data-testid="stSidebar"] .stMarkdown h3 {
        font-family: 'Fraunces', serif !important; color: var(--text-on-ink) !important; font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] .stMarkdown p { color: var(--text-on-ink-dim) !important; }
    .sidebar-kicker { font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; letter-spacing: 0.14em; text-transform: uppercase; color: var(--gold); margin: 1.2rem 0 0.3rem 0; }

    .stat-row { display: flex; gap: 0.9rem; flex-wrap: wrap; margin-bottom: 1.4rem; }
    .stat-card { flex: 1; min-width: 150px; background: var(--paper); border-radius: 3px; padding: 0.9rem 1.1rem; box-shadow: 0 1px 0 rgba(0,0,0,0.2), 0 6px 18px rgba(0,0,0,0.22); }
    .stat-num { font-family: 'Fraunces', serif; font-size: 1.7rem; font-weight: 600; color: var(--text-on-paper); line-height: 1; }
    .stat-label { font-family: 'IBM Plex Mono', monospace; font-size: 0.66rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--text-on-paper-dim); margin-top: 0.35rem; }

    .processing-card { background: var(--paper); border-radius: 3px; padding: 1.8rem 2rem 1.3rem 2rem; margin: 0.4rem 0 1.6rem 0; box-shadow: 0 1px 0 rgba(0,0,0,0.2), 0 10px 30px rgba(0,0,0,0.3); }
    .processing-head { display: flex; align-items: baseline; justify-content: space-between; margin-bottom: 1.1rem; border-bottom: 1px solid var(--paper-line); padding-bottom: 0.8rem; }
    .processing-head-title { font-family: 'Fraunces', serif; font-size: 1.15rem; font-weight: 600; color: var(--text-on-paper); }
    .processing-head-tag { font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; color: var(--gold); letter-spacing: 0.05em; }
    .p-step { display: flex; align-items: center; gap: 0.9rem; padding: 0.6rem 0; border-bottom: 1px dashed var(--paper-line); }
    .p-step:last-child { border-bottom: none; }
    .p-num { font-family: 'IBM Plex Mono', monospace; width: 28px; height: 28px; min-width: 28px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 0.8rem; font-weight: 600; border: 1.5px solid var(--paper-line); color: var(--text-on-paper-dim); }
    .p-num.active { border-color: var(--gold); color: var(--gold); background: rgba(201,154,75,0.12); animation: pulse 1.1s ease-in-out infinite; }
    .p-num.done { border-color: var(--success); background: var(--success); color: var(--paper); }
    @keyframes pulse { 0%, 100% { box-shadow: 0 0 0 0 var(--gold-soft); } 50% { box-shadow: 0 0 0 5px transparent; } }
    .p-body { flex: 1; }
    .p-title { font-weight: 600; font-size: 0.92rem; color: var(--text-on-paper-dim); }
    .p-title.active, .p-title.done { color: var(--text-on-paper); }
    .p-sub { font-size: 0.78rem; color: var(--text-on-paper-dim); margin-top: 0.1rem; }

    .empty-card { background: transparent; border: 1px dashed rgba(233, 227, 210, 0.22); border-radius: 4px; text-align: center; padding: 3.2rem 1.5rem; margin-top: 0.5rem; }
    .empty-emoji { font-size: 2.2rem; margin-bottom: 0.7rem; opacity: 0.85; }
    .empty-title { font-family: 'Fraunces', serif; font-size: 1.25rem; font-weight: 600; color: var(--text-on-ink); margin-bottom: 0.4rem; }
    .empty-sub { font-size: 0.88rem; color: var(--text-on-ink-dim); max-width: 420px; margin: 0 auto; }

    div[data-testid="stChatMessage"] { background: var(--paper) !important; border-radius: 3px !important; box-shadow: 0 1px 0 rgba(0,0,0,0.15), 0 4px 14px rgba(0,0,0,0.22); color: var(--text-on-paper) !important; }
    div[data-testid="stChatMessage"] p, div[data-testid="stChatMessage"] li, div[data-testid="stChatMessage"] span { color: var(--text-on-paper) !important; }
    div[data-testid="stChatMessageAvatarUser"] { background: var(--gold) !important; }
    div[data-testid="stChatMessageAvatarAssistant"] { background: var(--teal) !important; }

    .stButton > button { border-radius: 2px !important; font-weight: 600 !important; border: 1px solid var(--gold) !important; font-family: 'IBM Plex Sans', sans-serif !important; letter-spacing: 0.01em; }
    .stButton > button[kind="primary"] { background: var(--gold) !important; color: var(--ink) !important; }
    .stButton > button[kind="secondary"] { background: transparent !important; color: var(--gold) !important; }
    section[data-testid="stFileUploaderDropzone"] { background: var(--ink-3) !important; border: 1px dashed rgba(201,154,75,0.4) !important; border-radius: 3px !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================================
# Hero
# ============================================================================
st.markdown(
    """
    <div class="hero">
        <div class="scan-track"><div class="scan-line"></div></div>
        <div class="hero-eyebrow">Leitura assistida por IA · RAG</div>
        <div class="hero-title">Converse com seus <em>documentos</em>,<br>não apenas os armazene.</div>
        <p class="hero-subtitle">
            Envie PDFs, deixe a IA indexar cada página com embeddings vetoriais
            e faça perguntas em linguagem natural — toda resposta é baseada
            no texto original, com a fonte e a página citadas.
        </p>
        <div class="hero-meta">
            <span>Framework · <b>LangChain</b></span>
            <span>Modelos · <b>OpenAI / Ollama</b></span>
            <span>Índice vetorial · <b>FAISS</b></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================================
# Barra lateral: configuração do backend (OpenAI ou Ollama)
# ============================================================================
with st.sidebar:
    st.markdown("## Configurações")

    st.markdown('<div class="sidebar-kicker">Modelo de IA</div>', unsafe_allow_html=True)
    backend_label = st.radio(
        "Modelo de IA",
        options=["OpenAI (API)", "Ollama (local)"],
        index=0 if DEFAULT_BACKEND == "openai" else 1,
        label_visibility="collapsed",
        help=(
            "OpenAI: precisa de uma API key e créditos, mas é rápido e preciso.\n\n"
            "Ollama: roda 100% na sua máquina, sem custo, mas requer ter o "
            "Ollama instalado e os modelos baixados (ollama pull llama3.1)."
        ),
    )
    backend = BACKEND_OPENAI if backend_label == "OpenAI (API)" else BACKEND_OLLAMA

    ollama_base_url = DEFAULT_OLLAMA_BASE_URL
    if backend == BACKEND_OPENAI:
        api_key = st.text_input("OPENAI_API_KEY", type="password")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        chat_model_name = st.text_input("Modelo de chat", value=DEFAULT_OPENAI_CHAT_MODEL)
        embed_model_name = st.text_input("Modelo de embeddings", value=DEFAULT_OPENAI_EMBED_MODEL)
    else:
        ollama_base_url = st.text_input("Ollama base URL", value=DEFAULT_OLLAMA_BASE_URL)
        chat_model_name = st.text_input("Modelo de chat (Ollama)", value=DEFAULT_OLLAMA_CHAT_MODEL)
        embed_model_name = st.text_input("Modelo de embeddings (Ollama)", value=DEFAULT_OLLAMA_EMBED_MODEL)

    st.markdown('<div class="sidebar-kicker">Parâmetros de indexação</div>', unsafe_allow_html=True)
    chunk_size = st.slider("Tamanho do chunk (caracteres)", 300, 2000, DEFAULT_CHUNK_SIZE, step=100)
    chunk_overlap = st.slider("Overlap entre chunks", 0, 400, DEFAULT_CHUNK_OVERLAP, step=50)
    top_k = st.slider("Nº de trechos usados na resposta (top-k)", 1, 10, DEFAULT_TOP_K)

    st.markdown('<div class="sidebar-kicker">Documentos</div>', unsafe_allow_html=True)
    st.caption(
        "📎 Anexe seus PDFs direto na caixa de mensagem, "
        "ali embaixo, usando o clipe ao lado de onde você escreve."
    )

# ============================================================================
# Estado da sessão
# ============================================================================
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "index_stats" not in st.session_state:
    st.session_state.index_stats = None


# ============================================================================
# Tela de processamento — card de pergaminho com checklist ao vivo
# ============================================================================
def render_steps(container, steps, active_idx):
    rows_html = ""
    for i, (title, subtitle) in enumerate(steps):
        if i < active_idx:
            status, icon = "done", "✓"
        elif i == active_idx:
            status, icon = "active", str(i + 1)
        else:
            status, icon = "", str(i + 1)
        rows_html += f"""
        <div class="p-step">
            <div class="p-num {status}">{icon}</div>
            <div class="p-body">
                <div class="p-title {status}">{title}</div>
                <div class="p-sub">{subtitle}</div>
            </div>
        </div>
        """
    container.markdown(
        f"""
        <div class="processing-card">
            <div class="processing-head">
                <div class="processing-head-title">Processando documentos</div>
                <div class="processing-head-tag">EM ANDAMENTO</div>
            </div>
            {rows_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


processing_placeholder = st.empty()


def process_uploaded_pdfs(files):
    """Roda o pipeline de indexação (rag_core) mostrando o checklist ao vivo.
    Se já existir um índice, os novos PDFs são somados a ele (não substituem)."""
    steps = [
        ("Lendo os PDFs", f"Extraindo texto de {len(files)} arquivo(s)..."),
        ("Dividindo em chunks", "Quebrando o conteúdo em trechos menores e sobrepostos..."),
        ("Gerando embeddings", f"Convertendo os trechos em vetores via {backend_label}..."),
        ("Indexando no FAISS", "Montando o banco vetorial para busca semântica..."),
    ]
    try:
        render_steps(processing_placeholder, steps, active_idx=0)
        all_docs = load_pdfs(files)
        time.sleep(0.3)

        render_steps(processing_placeholder, steps, active_idx=1)
        chunks = split_docs(all_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        time.sleep(0.3)

        render_steps(processing_placeholder, steps, active_idx=2)
        embeddings = get_embeddings(backend, embed_model_name, ollama_base_url)
        time.sleep(0.2)

        render_steps(processing_placeholder, steps, active_idx=3)
        if st.session_state.vectorstore is None:
            st.session_state.vectorstore = FAISS.from_documents(chunks, embeddings)
        else:
            st.session_state.vectorstore.add_documents(chunks)

        render_steps(processing_placeholder, steps, active_idx=4)
        time.sleep(0.5)
        processing_placeholder.empty()

        prev = st.session_state.index_stats
        st.session_state.index_stats = {
            "files": (prev["files"] if prev else 0) + len(files),
            "pages": (prev["pages"] if prev else 0) + len(all_docs),
            "chunks": (prev["chunks"] if prev else 0) + len(chunks),
            "backend": backend_label,
        }
        st.toast(f"{len(files)} PDF(s) processado(s) com sucesso!", icon="✅")
        return True
    except Exception as e:
        processing_placeholder.empty()
        st.error(f"Erro ao processar documentos: {e}")
        return False


# ============================================================================
# Painel de status do índice
# ============================================================================
if st.session_state.index_stats:
    stats = st.session_state.index_stats
    st.markdown(
        f"""
        <div class="stat-row">
            <div class="stat-card"><div class="stat-num">{stats['files']}</div><div class="stat-label">Arquivo(s)</div></div>
            <div class="stat-card"><div class="stat-num">{stats['pages']}</div><div class="stat-label">Páginas lidas</div></div>
            <div class="stat-card"><div class="stat-num">{stats['chunks']}</div><div class="stat-label">Chunks indexados</div></div>
            <div class="stat-card"><div class="stat-num">{stats['backend'].split(' ')[0]}</div><div class="stat-label">Backend ativo</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================================================================
# Chat
# ============================================================================
if not st.session_state.messages and st.session_state.vectorstore is None:
    st.markdown(
        """
        <div class="empty-card">
            <div class="empty-emoji">📖</div>
            <div class="empty-title">A mesa de leitura está vazia</div>
            <div class="empty-sub">
                Clique no clipe 📎 ao lado da caixa de mensagem, ali embaixo,
                para anexar um ou mais PDFs e começar a conversar com o conteúdo.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Fontes usadas"):
                for s in msg["sources"]:
                    st.markdown(f"- **{s['source']}**, página {s['page']}")

# O parâmetro accept_file coloca um ícone de clipe (📎) do lado esquerdo da
# caixa de mensagem, permitindo anexar PDF(s) na mesma linha em que se escreve.
# Requer Streamlit >= 1.40. Em versões mais antigas, cai para um uploader
# tradicional acima do campo de chat.
try:
    user_input = st.chat_input(
        "Faça uma pergunta ou anexe PDFs com o clipe ao lado...",
        accept_file="multiple",
        file_type=["pdf"],
    )
    attached_files = (user_input.files if user_input and user_input.files else []) if user_input else []
    question = ((user_input.text or "").strip() if user_input else "")
    has_input = bool(user_input)
except TypeError:
    attached_files = st.file_uploader(
        "📎 Anexar PDF(s)", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed"
    ) or []
    question = st.chat_input("Faça uma pergunta sobre os documentos enviados...") or ""
    has_input = bool(attached_files) or bool(question)

if has_input:
    # 1) Se vieram PDFs anexados, processa e indexa antes de tudo
    if attached_files:
        process_uploaded_pdfs(attached_files)

    # 2) Se também veio uma pergunta escrita, responde na sequência
    if question:
        if st.session_state.vectorstore is None:
            st.warning("Anexe ao menos um PDF (clipe 📎) antes de perguntar.")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Buscando nos documentos e gerando resposta..."):
                    try:
                        llm = get_llm(backend, chat_model_name, ollama_base_url)
                        retriever = st.session_state.vectorstore.as_retriever(
                            search_kwargs={"k": top_k}
                        )
                        rag_chain = build_rag_chain(llm, retriever)

                        result = rag_chain.invoke({"input": question})
                        answer = result["answer"]
                        sources = [
                            {
                                "source": d.metadata.get("source", "desconhecido"),
                                "page": d.metadata.get("page", "?"),
                            }
                            for d in result.get("context", [])
                        ]

                        st.markdown(answer)
                        if sources:
                            with st.expander("Fontes usadas"):
                                for s in sources:
                                    st.markdown(f"- **{s['source']}**, página {s['page']}")

                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer, "sources": sources}
                        )
                    except Exception as e:
                        st.error(f"Erro ao gerar resposta: {e}")
    elif attached_files:
        st.rerun()
