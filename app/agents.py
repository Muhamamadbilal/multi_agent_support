"""Multi-agent support workflow built with LangGraph.

                      ┌──> policy_agent (RAG) ──┬──> END
    START ─> router ──┼──> order_agent (tools) ─┤
                      ├──> general_agent ───────┤
                      └──> handoff_agent <──────┘ (also reached when RAG finds nothing)

The router is an LLM classifier with a keyword fallback. Each specialist has one job.
"""
import json
import re
from typing import Optional, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from app import config, store
from app.knowledge import KnowledgeBase
from app.tools import ORDER_TOOLS

ROUTES = ("policy", "order", "handoff", "general")

ROUTER_PROMPT = """You route customer messages for ShopNest, an online store in Pakistan.
Reply with exactly one word:
- order: about a specific order (status, tracking, delivery of their order, starting a return for their order)
- policy: a general question about store rules (returns, refunds, shipping, warranty, payments, account, privacy)
- handoff: the customer asks for a human, is angry, reports a payment problem, damage or fraud, or wants a complaint
- general: greetings, thanks, or anything unrelated to the store
Use the recent conversation only to understand follow-ups (e.g. the customer sending an email address the order agent asked for).
Recent conversation: {context}
Latest message: {message}
Route:"""

POLICY_PROMPT = """You are ShopNest's support assistant. Answer the question using ONLY the policy excerpts below.
After each fact, cite its source in square brackets, e.g. [returns]. If the excerpts do not contain the answer,
reply exactly: NOT_FOUND
Policy excerpts:
{context}"""

ORDER_PROMPT = """You are ShopNest's order support agent. Use the tools to answer questions about the customer's order.
Rules: you need both the order ID (like ORD-1005) and the email used for the order before calling a tool;
if either is missing, ask the customer for it. Never guess IDs or emails. If a tool returns an error, explain it simply.
Keep answers short."""

GENERAL_PROMPT = "You are ShopNest's friendly support assistant. Reply briefly. You help with orders, returns, shipping, warranty and payments."


class SupportState(TypedDict, total=False):
    message: str
    history: list          # previous turns: [{"role": "user"|"assistant", "content": str}]
    route: str
    answer: str
    sources: list
    tool_calls: list
    ticket_id: Optional[str]
    path: list             # agents visited, for transparency and evaluation


def keyword_route(message: str) -> str:
    m = message.lower()
    if re.search(r"\b(human|agent|manager|complain|complaint|angry|fraud|double charg|charged twice|damaged|broken)\b", m):
        return "handoff"
    if re.search(r"ord-?\s?\d+|\bmy order\b|\btrack|\bwhere is my\b|\bparcel\b", m):
        return "order"
    if re.search(r"return|refund|ship|deliver|warrant|pay|cod|cash on delivery|instal|account|privacy|cancel|exchange|discount|student", m):
        return "policy"
    return "general"


def _history_messages(history):
    out = []
    for turn in (history or [])[-6:]:
        out.append(HumanMessage(turn["content"]) if turn["role"] == "user" else AIMessage(turn["content"]))
    return out


def build_graph(llm, kb: KnowledgeBase):
    order_llm = llm.bind_tools(ORDER_TOOLS)
    tools_by_name = {t.name: t for t in ORDER_TOOLS}

    def router(state: SupportState) -> SupportState:
        context = " | ".join(t["content"] for t in (state.get("history") or [])[-2:]) or "(none)"
        reply = llm.invoke(ROUTER_PROMPT.format(context=context, message=state["message"])).content
        word = (reply or "").strip().lower().split()
        route = word[0].strip(".:,*") if word else ""
        if route not in ROUTES:  # fallback when the model replies with something unexpected
            route = keyword_route(state["message"])
            if route == "general" and context != "(none)":
                route = keyword_route(context)
        return {"route": route, "path": ["router"]}

    def policy_agent(state: SupportState) -> SupportState:
        hits = kb.search(state["message"])
        path = state["path"] + ["policy_agent"]
        if not hits:
            return {"answer": "NOT_FOUND", "sources": [], "path": path}
        context = "\n".join(f"[{h['source']}] {h['text']}" for h in hits)
        msgs = [SystemMessage(POLICY_PROMPT.format(context=context)), *_history_messages(state.get("history")),
                HumanMessage(state["message"])]
        answer = llm.invoke(msgs).content.strip()
        cited = sorted({h["source"] for h in hits if f"[{h['source']}]" in answer}) or sorted({h["source"] for h in hits})
        return {"answer": answer, "sources": cited if "NOT_FOUND" not in answer else [], "path": path}

    def order_agent(state: SupportState) -> SupportState:
        msgs = [SystemMessage(ORDER_PROMPT), *_history_messages(state.get("history")), HumanMessage(state["message"])]
        calls_log = []
        for _ in range(config.MAX_TOOL_STEPS):
            ai = order_llm.invoke(msgs)
            msgs.append(ai)
            if not getattr(ai, "tool_calls", None):
                break
            for call in ai.tool_calls:
                fn = tools_by_name.get(call["name"])
                result = fn.invoke(call["args"]) if fn else json.dumps({"error": f"Unknown tool {call['name']}"})
                calls_log.append({"tool": call["name"], "args": call["args"], "result": result})
                msgs.append(ToolMessage(content=result, tool_call_id=call.get("id") or call["name"]))
        else:
            ai = AIMessage("Sorry, I couldn't finish that. Let me connect you to a human agent.")
        return {"answer": ai.content.strip(), "tool_calls": calls_log, "path": state["path"] + ["order_agent"]}

    def general_agent(state: SupportState) -> SupportState:
        msgs = [SystemMessage(GENERAL_PROMPT), *_history_messages(state.get("history")), HumanMessage(state["message"])]
        return {"answer": llm.invoke(msgs).content.strip(), "path": state["path"] + ["general_agent"]}

    def handoff_agent(state: SupportState) -> SupportState:
        reason = "no_policy_answer" if state.get("route") == "policy" else "customer_request"
        convo = (state.get("history") or []) + [{"role": "user", "content": state["message"]}]
        ticket = store.add_ticket(summary=state["message"][:200], conversation=convo, reason=reason)
        answer = (f"I've passed this to our support team (ticket {ticket['ticket_id']}). A human agent will contact you "
                  f"within working hours, Monday to Saturday, 9 AM to 9 PM.")
        return {"answer": answer, "ticket_id": ticket["ticket_id"], "path": state["path"] + ["handoff_agent"]}

    def after_policy(state: SupportState) -> str:
        return "handoff_agent" if "NOT_FOUND" in state["answer"] else END

    g = StateGraph(SupportState)
    g.add_node("router", router)
    g.add_node("policy_agent", policy_agent)
    g.add_node("order_agent", order_agent)
    g.add_node("general_agent", general_agent)
    g.add_node("handoff_agent", handoff_agent)
    g.add_edge(START, "router")
    g.add_conditional_edges("router", lambda s: f"{s['route']}_agent",
                            ["policy_agent", "order_agent", "handoff_agent", "general_agent"])
    g.add_conditional_edges("policy_agent", after_policy, ["handoff_agent", END])
    for node in ("order_agent", "general_agent", "handoff_agent"):
        g.add_edge(node, END)
    return g.compile()


class SupportSystem:
    """Convenience wrapper used by the API, the CLI and the evaluation script."""

    def __init__(self, llm=None, kb: KnowledgeBase = None):
        if llm is None:
            from app.llm import get_llm
            llm = get_llm()
        self.kb = kb or KnowledgeBase()
        if self.kb.count() == 0:
            self.kb.ingest()
        self.graph = build_graph(llm, self.kb)

    def ask(self, message: str, history: list = None) -> dict:
        state = self.graph.invoke({"message": message, "history": history or [], "sources": [], "tool_calls": [],
                                   "ticket_id": None, "path": []})
        return {"answer": state["answer"], "route": state["route"], "agents": state["path"],
                "sources": state.get("sources", []), "tool_calls": state.get("tool_calls", []),
                "ticket_id": state.get("ticket_id")}
