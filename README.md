<div align="center">

# ⚡ RagForge

### End-to-End RAG Pipeline — FastAPI · LangChain · Qdrant · GPT-4o

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-00a393.svg)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.3+-1C3C3C.svg)](https://python.langchain.com)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF.svg)](https://github.com/features/actions)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![AWS](https://img.shields.io/badge/AWS-App%20Runner-FF9900.svg)](https://aws.amazon.com/apprunner/)

</div>

---

## Overview

**RagForge** is a production-ready, end-to-end Retrieval-Augmented Generation pipeline. Upload documents, ask questions, get accurate answers with source attribution and optional RAGAS quality evaluation.

## Architecture

```
User → FastAPI → Document Processor → OpenAI Embeddings → Qdrant
                       ↓
               RAG Chain (LangChain)
                       ↓
              GPT-4o-mini → RAGAS Evaluator → LangSmith
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| API | FastAPI + Uvicorn |
| RAG | LangChain 0.3 |
| Vector DB | Qdrant Cloud |
| Embeddings | text-embedding-3-small |
| LLM | GPT-4o-mini |
| Evaluation | RAGAS |
| Observability | LangSmith |
| Container | Docker |
| Cloud | AWS App Runner |
| CI/CD | GitHub Actions |

## Quick Start

```bash
# 1. Clone
git clone https://github.com/yourusername/ragforge.git
cd ragforge

# 2. Create conda environment
conda create -n ragforge python=3.12 -y
conda activate ragforge

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env with your API keys

# 5. Run
uvicorn app.main:app --reload
```

Open http://localhost:8000 for the UI, http://localhost:8000/docs for Swagger.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/documents/upload` | Upload PDF, TXT, or CSV |
| GET | `/documents/info` | Collection stats |
| DELETE | `/documents/collection` | Wipe all documents |
| POST | `/query` | Ask a question |
| POST | `/query/stream` | Streaming response |
| POST | `/query/search` | Semantic search only |
| GET | `/health` | Liveness check |
| GET | `/health/ready` | Readiness + DB status |

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | Yes | OpenAI API key |
| `QDRANT_URL` | Yes | Qdrant Cloud URL |
| `QDRANT_API_KEY` | Yes | Qdrant API key |
| `LLM_MODEL` | No | Default: `gpt-4o-mini` |
| `CHUNK_SIZE` | No | Default: `1000` |
| `LANGCHAIN_TRACING_V2` | No | Enable LangSmith |

## Development

```bash
# Install dev deps
pip install -r requirements-dev.txt

# Run tests with coverage
pytest

# Format
black app/ tests/

# Lint
ruff check app/ tests/
```

## Docker

```bash
docker-compose up --build
```

## License

MIT
