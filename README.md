# Multi-Agent Customer Support System (LangGraph + RAG)

A customer support assistant for **ShopNest**, a fictional online store in Pakistan, built as a **multi-agent system with LangGraph**. A router agent reads each message and sends it to the right specialist:

- **Policy agent (RAG):** answers questions about returns, shipping, warranty and payments from the store's policy documents, stored in **ChromaDB**, and **cites the document** each answer comes from.
- **Order agent (tool calling):** checks order status, tracks shipments and starts returns. It **verifies the customer** (order ID + email) before showing any order data, and applies the real return rules (return window, non-returnable items).
- **Handoff agent:** creates a support ticket for a human when the customer asks for one, reports a payment problem or damage, or when the policy agent can't find an answer.
- **General agent:** greetings and small talk.

It's served as a **FastAPI REST API** with a small web chat page, packaged with **Docker**, and runs on a local LLM (**Llama 3.1 via Ollama**) or any **OpenAI-compatible API** (OpenAI, Groq) for cloud deployment.

## Architecture

```mermaid
flowchart LR
    C[Customer] -->|POST /chat| API[FastAPI]
    API --> R{Router agent}
    R -->|policy| P[Policy agent<br/>RAG]
    R -->|order| O[Order agent<br/>tool calling]
    R -->|handoff| H[Handoff agent<br/>creates ticket]
    R -->|general| G[General agent]
    P -->|no answer found| H
    P <--> V[(ChromaDB<br/>policy chunks)]
    O <--> T[Order tools<br/>status · tracking · returns]
    T <--> D[(Orders DB)]
```

Every response includes the **agents visited**, the **sources cited** and the **tools called**, so each answer can be traced.

## Tech stack

Python · LangGraph · LangChain · Llama 3.1 · Ollama · OpenAI-compatible APIs · ChromaDB · RAG · FastAPI · Pydantic · Docker · Pytest

## Run locally

```bash
# 1. Install Ollama (https://ollama.com) and pull the model
ollama pull llama3.1

# 2. Install dependencies (Python 3.10+)
pip install -r requirements.txt
cp .env.example .env

# 3. Start the API, then open http://localhost:8000
uvicorn app.api:app --reload
```

API docs (Swagger UI): http://localhost:8000/docs

Terminal chat: `python cli.py`

Sample customers for testing: order `ORD-1004` with email `ayesha3@example.com`. Every order follows the pattern `ORD-(1001+i)` with email `<name><i>@example.com`. See `data/orders.json` after the first run.

## Run with Docker

```bash
docker compose up --build
docker compose exec ollama ollama pull llama3.1   # first time only
```

Then open http://localhost:8000.

## Deploy to the cloud

See [DEPLOY.md](DEPLOY.md) for deployment to **Google Cloud Run** using a hosted LLM API.

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/chat` | `{"message": "...", "session_id": "optional"}` → answer, route, agents, sources, tool calls, ticket ID, latency |
| `GET` | `/health` | Status, model name and number of indexed policy chunks |
| `POST` | `/ingest` | Re-index the policy documents after editing them |
| `DELETE` | `/sessions/{id}` | Clear a conversation's memory |

## Evaluation

```bash
python evaluate.py
```

Runs 30 labelled customer messages and reports:

| Metric | Result |
|---|---|
| Routing accuracy | _run and fill in_ |
| RAG source accuracy (correct policy cited) | _run and fill in_ |
| Order tool accuracy | _run and fill in_ |
| Average response time | _run and fill in_ |

## Tests

```bash
pytest -q
```

10 tests run with a scripted fake LLM (no model or internet needed). They cover policy chunking and retrieval, routing, customer verification, return rules, the RAG, tool and handoff paths, and the API endpoints.

## Project structure

```
app/
  agents.py      LangGraph workflow: router + policy, order, handoff and general agents
  knowledge.py   Policy chunking, ChromaDB indexing and retrieval
  tools.py       Order tools with customer verification and return rules
  store.py       Synthetic order data, returns and support tickets
  llm.py         Ollama or OpenAI-compatible LLM
  api.py         FastAPI endpoints and session memory
  static/        Web chat page
data/policies/   Store policy documents (the RAG knowledge base)
evaluate.py      Routing, RAG and tool-use evaluation
cli.py           Terminal chat
tests/           Pytest suite
Dockerfile, docker-compose.yml
```

## Limitations

Portfolio project with synthetic orders and policies. Session memory is in-process, so it resets when the server restarts. Tickets and returns are stored in JSON files rather than a database.
