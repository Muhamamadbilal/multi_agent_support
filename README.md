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

| Metric | First run | After prompt changes |
|---|---|---|
| Routing accuracy | 90.0% (27/30) | 90.0% (27/30) |
| RAG source accuracy (correct policy cited) | 63.2% (12/19) | **84.2% (16/19)** |
| Order tool accuracy | 100% (4/4) | 100% (4/4) |
| Average response time | 14.9 s | 18.5 s (p95: 30.7 s) |

Model: llama3.1 (8B) running locally through Ollama.

**What changed:** in the first run the policy agent handed 4 questions to a human although the answer was in the
documents, and the general agent invented support hours. The router, policy and general prompts were rewritten to fix this.

**Remaining errors:** 3 policy questions (OTP, cancelling an order, student discount) are still sent to the wrong agent.

**Note:** the prompts were improved using failures from this same test set, so the second score may be optimistic for
new questions. The RAG metric checks which document was cited, not the wording of the answer.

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
