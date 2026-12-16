import json
from datetime import date, timedelta

from app import store
from app.agents import keyword_route
from app.knowledge import chunk_markdown
from app.tools import get_order_status, request_return, track_shipment


def test_chunking_keeps_sections():
    chunks = chunk_markdown("# Doc\n\n## A part\nText one.\n\n## B part\nText two.", "doc")
    assert [c["section"] for c in chunks] == ["A part", "B part"]
    assert chunks[0]["text"].startswith("Doc - A part")


def test_knowledge_base_retrieves_right_policy(system):
    assert system.kb.count() > 20
    assert system.kb.search("How many days do I have to return electronics?")[0]["source"] == "returns"
    assert system.kb.search("Which payment methods do you accept, JazzCash?")[0]["source"] == "payments"


def test_keyword_router():
    assert keyword_route("I want to speak to a human") == "handoff"
    assert keyword_route("where is my order ORD-1004") == "order"
    assert keyword_route("what is your refund policy") == "policy"
    assert keyword_route("hello there") == "general"


def test_order_tools_require_matching_email():
    o = store.load_orders()[0]
    assert "Verification failed" in get_order_status.invoke({"order_id": o["order_id"], "email": "wrong@x.com"})
    assert json.loads(get_order_status.invoke({"order_id": o["order_id"], "email": o["email"]}))["order_id"] == o["order_id"]
    assert "No order found" in track_shipment.invoke({"order_id": "ORD-9999", "email": o["email"]})


def test_return_rules():
    orders = store.load_orders()
    not_delivered = next(o for o in orders if o["status"] != "delivered")
    assert "Only delivered" in request_return.invoke({"order_id": not_delivered["order_id"], "email": not_delivered["email"], "reason": "x"})
    ok = next(o for o in orders if o["status"] == "delivered" and o["items"][0]["category"] not in ("cosmetics", "electronics"))
    ok["delivered_on"] = (date.today() - timedelta(days=2)).isoformat()
    store._write(store.ORDERS_FILE, orders)
    res = json.loads(request_return.invoke({"order_id": ok["order_id"], "email": ok["email"], "reason": "wrong size"}))
    assert res["return"]["status"] == "pickup_scheduled"
    assert "already been requested" in request_return.invoke({"order_id": ok["order_id"], "email": ok["email"], "reason": "again"})


def test_policy_question_goes_to_rag_with_sources(system):
    out = system.ask("What is the refund policy for returned items?")
    assert out["agents"] == ["router", "policy_agent"] and out["sources"]


def test_order_question_uses_tools(system):
    o = store.load_orders()[1]
    out = system.ask(f"Where is my order {o['order_id']}? email {o['email']}")
    assert out["route"] == "order" and out["tool_calls"] and o["order_id"] in out["tool_calls"][0]["result"]


def test_order_question_without_email_asks_for_it(system):
    out = system.ask("Where is my order ORD-1003?")
    assert not out["tool_calls"] and "email" in out["answer"].lower()


def test_human_request_creates_ticket(system):
    out = system.ask("I was charged twice, let me talk to a human")
    assert out["agents"][-1] == "handoff_agent" and out["ticket_id"].startswith("TCK-")


def test_api_chat_and_health(system):
    from fastapi.testclient import TestClient
    from app import api
    api.app.dependency_overrides[api.get_system] = lambda: system
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/chat", json={"message": "Do you ship internationally?"})
    assert r.status_code == 200 and r.json()["route"] == "policy"
    r2 = client.post("/chat", json={"message": "thanks!", "session_id": r.json()["session_id"]})
    assert r2.json()["route"] == "general"
    assert client.post("/chat", json={"message": ""}).status_code == 422
