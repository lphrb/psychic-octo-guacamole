# Agentic RAG System

RAG system with AI agents for document search and question answering.

## ⚡ Setup

```bash
git clone https://github.com/lphrb/psychic-octo-guacamole
cd agentic-rag
cp .env.example .env
docker compose up --build -d
docker compose ps
```

## 🔗 Services

- **OpenWebUI**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **Phoenix**: http://localhost:6006
- **PostgreSQL**: localhost:5432
- **Ollama**: localhost:11434

## 🧠 Install Models

```bash
docker exec ollama ollama pull nomic-embed-text
docker exec ollama ollama pull llama3
```

## 📚 Document Upload

```bash
# Default chunk size (1000 characters)
curl -X POST -F "file=@document.docx" http://localhost:8000/api/document-upload

# Custom chunk size
curl -X POST -F "file=@document.docx" -F "chunk_size=500" http://localhost:8000/api/document-upload
```

**Process:**
1. File saved to `data/source_docs/`
2. Document split into chunks → saved to `data/processed_docs/filename_chunks.json`
3. Chunks indexed → stored in PostgreSQL vector database

**Formats:** `.docx`, `.doc`, `.md`

## 🧪 Testing

### Search:

```bash
curl -X POST http://localhost:8000/api/rag \
  -H "Content-Type: application/json" \
  -d '{"query": "your question"}'
```

### Chat with Agents:

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "your question", "model": "llama3"}'
```

**Workflow:**
- Find relevant documents
- **Data Analyst** agent verifies facts
- **Content Formatter** agent creates answer with citations [1][2][3]

### Status Check:

```bash
docker compose logs -f backend
docker compose logs backend | grep "\[PROCESSOR\]"
docker exec postgres_db psql -U rag_user -d rag_db -c "SELECT COUNT(*) FROM data_rag_vectors;"
```

### Reset Index:

```bash
docker exec postgres_db psql -U rag_user -d rag_db -c "DROP TABLE IF EXISTS data_rag_vectors CASCADE;"
curl -X POST -F "file=@document.doc" http://localhost:8000/api/document-upload
```

## 📈 Monitoring

Open http://localhost:6006 for system traces:
- Document uploads
- Search operations
- Agent processing
- Request timeline

## 🔧 Code Quality

```bash
uv run ruff check
uv run ruff check --fix
```
