# Simple RAG: RagForge, OpenAI edition

The basic RAG pattern: one search, one prompt, one answer. FastAPI, LangChain, Qdrant and OpenAI.
For the version that plans, checks and acts, see [the agentic RAG](https://github.com/satyam88/langgraph-agentic-rag-customer-support).

```
Upload (PDF/TXT/MD/CSV/URL) -> split -> text-embedding-3-small -> Qdrant
Question -> embed -> top 4 chunks -> prompt with context -> gpt-6-luna -> answer + sources
```

## What changed from the first version

The first version is still in the history: [commit 7ea8bb5](https://github.com/satyam88/end-to-end-rag-pipeline/tree/7ea8bb5).

| Layer | First version | This version | Why |
|---|---|---|---|
| Answer model | `gpt-4o-mini` | `gpt-6-luna` | OpenAI shuts `gpt-4o-mini` down on 14 January 2027 and names `gpt-6-luna` as the replacement |
| Model control | `temperature=0` | `reasoning_effort="low"` | GPT-6 models are reasoning models |
| Embeddings | `text-embedding-3-small`, 1536 | the same | Still active |
| Framework | LangChain 0.3 | LangChain 1.x | Current major version |
| Vector DB | Qdrant Cloud | Qdrant in Docker, or Cloud | Runs on a laptop |
| Evaluation | RAGAS | `app/core/evaluator.py` | Two small checks, fewer packages |

## Run it

```bash
docker run -d --name qdrant -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant:v1.20.2
conda create -p venv python=3.12 -y
conda activate ./venv            # Windows: conda activate .\venv
pip install -r requirements.txt
cp .env.example .env             # then put your OPENAI_API_KEY in .env
uvicorn app.main:app --port 8001
```

To build it yourself from an empty folder, follow the course guide "Build a Simple RAG Step by Step". The small scripts in `checks/` test one part each, for example `python -m checks.check_rag`.

Open http://localhost:8001 for the page and http://localhost:8001/docs for the API.

This is a teaching app: it has no login. Do not put it on the internet as it is.
