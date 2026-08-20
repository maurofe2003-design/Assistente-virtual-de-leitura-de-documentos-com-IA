# 📖 Assistente Virtual de Leitura de Documentos/PDFs com IA (RAG)

Aplicação de **Retrieval-Augmented Generation (RAG)** que permite conversar
com o conteúdo de arquivos PDF. Construída com **LangChain**, com suporte a
**OpenAI API** ou **Ollama** (modelos open-source locais), e **FAISS** como
banco vetorial. Inclui interface web (Streamlit) e interface de linha de
comando (CLI), ambas compartilhando a mesma lógica de RAG.

## 🧠 Como funciona (arquitetura RAG)

```
 PDF(s) enviados
       │
       ▼
 1. Loading        → PyPDFLoader extrai o texto de cada página
       │
       ▼
 2. Chunking        → RecursiveCharacterTextSplitter divide o texto em
                       pedaços menores (chunks), com overlap para não
                       perder contexto entre eles
       │
       ▼
 3. Embedding       → Cada chunk é transformado em um vetor numérico
                       (OpenAIEmbeddings ou OllamaEmbeddings)
       │
       ▼
 4. Indexação       → Os vetores são armazenados no FAISS (vector store
                       local, em memória)
       │
       ▼
 5. Pergunta do     → A pergunta também é transformada em vetor e usada
    usuário            para buscar os chunks mais similares (top-k)
       │
       ▼
 6. Geração         → Os chunks recuperados + a pergunta são enviados ao
                       LLM (GPT via OpenAI ou modelo local via Ollama),
                       que gera a resposta citando as fontes
```

Esse padrão evita que o LLM "alucine": ele só responde com base no que
realmente está nos documentos, e a aplicação mostra as páginas/fontes
usadas para cada resposta.

## 🗂️ Estrutura do projeto

```
rag-pdf-assistant/
├── app.py                    # Interface web (Streamlit) — só cuida da UI
├── cli.py                    # Interface de linha de comando — só cuida do terminal
├── rag_core/                 # Lógica de RAG, reaproveitada por app.py e cli.py
│   ├── __init__.py           # Exporta as funções públicas do pacote
│   ├── config.py             # Carrega config/settings.json + o template de prompt
│   ├── pdf_loader.py         # Leitura/extração de texto dos PDFs
│   ├── text_splitter.py      # Divisão do texto em chunks
│   ├── models.py             # Construção de LLM e embeddings (OpenAI/Ollama)
│   └── rag_chain.py          # Montagem da chain de retrieval + geração
├── config/
│   └── settings.json         # Modelos padrão, chunk size, top-k etc. (editável)
├── tests/
│   └── test_rag_core.py      # Testes unitários (offline, sem chamadas de API)
├── docs/                     # Coloque aqui os PDFs para testar via CLI
├── assets/                   # Prints/GIFs para ilustrar este README
├── Dockerfile                # Build da imagem da aplicação
├── docker-compose.yml        # App + Ollama (opcional) orquestrados juntos
├── .dockerignore
├── requirements.txt
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

**Por que separar a lógica (`rag_core/`) da interface (`app.py` / `cli.py`)?**
Assim o mesmo pipeline de RAG é usado nas duas interfaces sem duplicar
código, fica mais fácil de testar (os testes não dependem do Streamlit) e
fica mais fácil de estender (ex.: adicionar uma API REST no futuro,
reaproveitando `rag_core/` como está).

## 🚀 Como rodar

### 1. Instalar dependências
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Escolher o backend de IA

**Opção A — OpenAI (mais simples, requer créditos na API)**
- Cole sua `OPENAI_API_KEY` na barra lateral do app (interface web), ou
  copie `.env.example` para `.env` e preencha (usado pela CLI).

**Opção B — Ollama (gratuito, roda localmente)**
```bash
# instale o Ollama: https://ollama.com
ollama pull llama3.1          # modelo de chat
ollama pull nomic-embed-text  # modelo de embeddings
ollama serve                  # garante que o servidor está rodando
```

### 3. Rodar a interface web
```bash
streamlit run app.py
```
Acesse `http://localhost:8501`, anexe um ou mais PDFs pelo clipe 📎 ao lado
da caixa de mensagem, e comece a perguntar.

### 4. Ou rodar via linha de comando
```bash
python cli.py --pdfs docs/seu_arquivo.pdf --backend openai
# ou
python cli.py --pdfs docs/seu_arquivo.pdf --backend ollama
```

### 5. Rodar os testes (opcional)
```bash
pytest tests/
```

## 🐳 Rodando com Docker

Não precisa instalar Python nem gerenciar `venv` — o Docker cuida de tudo.

**Só a interface web (usando OpenAI):**
```bash
export OPENAI_API_KEY=sua-chave-aqui   # Windows (PowerShell): $env:OPENAI_API_KEY="sua-chave-aqui"
docker compose up app
```
Acesse `http://localhost:8501`.

**Interface web + Ollama local (100% grátis, tudo em containers):**
```bash
docker compose --profile ollama up -d
docker compose exec ollama ollama pull llama3.1
docker compose exec ollama ollama pull nomic-embed-text
```
Depois, na barra lateral do app, escolha "Ollama (local)" — o `docker-compose.yml`
já configura o app para conversar com o container do Ollama pela rede interna.

Os PDFs colocados em `docs/` e as configurações em `config/settings.json`
ficam disponíveis dentro do container automaticamente (montados como volumes).

## ⚙️ Configuração via JSON

Os valores padrão do app (modelos, tamanho de chunk, overlap, top-k, backend
inicial) ficam em `config/settings.json` — edite esse arquivo para mudar o
comportamento padrão sem tocar em código Python:

```json
{
  "openai": { "chat_model": "gpt-4o-mini", "embed_model": "text-embedding-3-small" },
  "ollama": { "chat_model": "llama3.1", "embed_model": "nomic-embed-text", "base_url": "http://localhost:11434" },
  "chunking": { "chunk_size": 1000, "chunk_overlap": 150 },
  "retrieval": { "top_k": 4 },
  "default_backend": "openai"
}
```

Esses valores são apenas o ponto de partida — tanto a interface web (sliders
na barra lateral) quanto a CLI (flags como `--chunk-size`) permitem
sobrescrevê-los a qualquer momento.

## ⚙️ Parâmetros ajustáveis

| Parâmetro | O que faz |
|---|---|
| Tamanho do chunk | Quantos caracteres cada pedaço de texto tem. Chunks menores = respostas mais precisas mas com menos contexto; chunks maiores = mais contexto mas menos foco. |
| Overlap | Sobreposição entre chunks consecutivos, para não cortar frases/ideias ao meio. |
| Top-k | Quantos chunks mais relevantes são enviados ao modelo para gerar a resposta. |

## 🔧 Possíveis evoluções

- Trocar FAISS (em memória) por **ChromaDB** persistente em disco, para
  não precisar reprocessar os PDFs a cada execução.
- Adicionar **memória de conversa** (histórico multi-turno com
  `create_history_aware_retriever` do LangChain).
- Suporte a outros formatos (`.docx`, `.txt`, páginas web) usando outros
  `Loaders` do LangChain.
- Expor `rag_core/` como uma API (FastAPI), reaproveitando o pacote como está.
- Re-ranking dos resultados (ex.: Cohere Rerank) antes de enviar ao LLM,
  para melhorar a precisão em bases de documentos grandes.

## 📄 Licença

MIT — veja o arquivo [LICENSE](LICENSE).
