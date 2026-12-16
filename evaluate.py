"""Evaluate the multi-agent system: routing accuracy, RAG source accuracy, tool use and latency.

    python evaluate.py              # uses the LLM set in .env (Ollama by default)

Writes eval_results.json. Returns and tickets created during the run go to a temporary data folder.
"""
import json
import os
import shutil
import statistics
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).parent
TMP = Path(tempfile.mkdtemp())
shutil.copytree(ROOT / "data" / "policies", TMP / "policies")
os.environ["DATA_DIR"] = str(TMP)  # keep real data untouched; must be set before importing app

from app import store  # noqa: E402
from app.agents import SupportSystem  # noqa: E402
from app.llm import model_name  # noqa: E402


def build_cases():
    orders = store.load_orders()
    o1, o2, o3 = orders[3], orders[8], orders[15]
    return [
        # (message, expected route, expected policy source or tool)
        ("What is your return policy?", "policy", "returns"),
        ("How long do refunds take to reach my card?", "policy", "returns"),
        ("Can I return opened cosmetics?", "policy", "returns"),
        ("How many days do I have to return a faulty phone?", "policy", "returns"),
        ("Is exchanging a size free?", "policy", "returns"),
        ("How long does delivery take to Multan?", "policy", "shipping"),
        ("Is shipping free?", "policy", "shipping"),
        ("Do you deliver to Dubai?", "policy", "shipping"),
        ("What happens if I'm not home when the courier comes?", "policy", "shipping"),
        ("How long is the warranty on a smart watch?", "policy", "warranty"),
        ("Does warranty cover water damage?", "policy", "warranty"),
        ("Can I pay with JazzCash?", "policy", "payments"),
        ("What is the cash on delivery limit?", "policy", "payments"),
        ("Do you offer instalments on credit cards?", "policy", "payments"),
        ("Will you ever ask for my OTP?", "policy", "account_privacy"),
        ("How do I delete my account?", "policy", "account_privacy"),
        ("Can I cancel an order before it ships?", "policy", "faq"),
        ("What are your support hours?", "policy", "faq"),
        ("Do students get a discount?", "policy", "faq"),
        (f"What's the status of {o1['order_id']}? My email is {o1['email']}", "order", "get_order_status"),
        (f"Track my parcel {o2['order_id']}, email {o2['email']}", "order", "track_shipment"),
        (f"I want to return order {o3['order_id']}, it doesn't fit. Email: {o3['email']}", "order", "request_return"),
        (f"Has order {o2['order_id']} been delivered? {o2['email']}", "order", "get_order_status|track_shipment"),
        ("Where is my order ORD-1010?", "order", None),
        ("I want to talk to a human agent", "handoff", None),
        ("I was charged twice for the same order!", "handoff", None),
        ("My parcel arrived damaged and I'm really angry", "handoff", None),
        ("I want to file a complaint about your courier", "handoff", None),
        ("Hi there!", "general", None),
        ("Thanks for your help", "general", None),
    ]


def main():
    system = SupportSystem()
    rows, latencies = [], []
    cases = build_cases()
    print(f"Model: {model_name()}  |  {len(cases)} test messages\n")
    for message, exp_route, exp_target in cases:
        t0 = time.perf_counter()
        out = system.ask(message)
        latency = round(time.perf_counter() - t0, 2)
        latencies.append(latency)
        route_ok = out["route"] == exp_route
        target_ok = None
        if exp_route == "policy" and exp_target:
            target_ok = exp_target in out["sources"]
        elif exp_route == "order" and exp_target:
            target_ok = any(t["tool"] in exp_target.split("|") for t in out["tool_calls"])
        rows.append({"message": message, "expected_route": exp_route, "route": out["route"], "route_ok": route_ok,
                     "expected_target": exp_target, "target_ok": target_ok, "agents": out["agents"],
                     "sources": out["sources"], "tools": [t["tool"] for t in out["tool_calls"]],
                     "answer": out["answer"], "latency_s": latency})
        mark = "PASS" if route_ok and target_ok is not False else "FAIL"
        print(f"{mark}  {exp_route:<8} -> {out['route']:<8} {message[:58]:<58} ({latency}s)")

    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None  # noqa: E731
    summary = {
        "model": model_name(),
        "test_messages": len(rows),
        "routing_accuracy_pct": pct([r["route_ok"] for r in rows]),
        "rag_source_accuracy_pct": pct([r["target_ok"] for r in rows if r["expected_route"] == "policy" and r["target_ok"] is not None]),
        "order_tool_accuracy_pct": pct([r["target_ok"] for r in rows if r["expected_route"] == "order" and r["target_ok"] is not None]),
        "avg_latency_s": round(statistics.mean(latencies), 2),
        "p95_latency_s": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2),
    }
    Path("eval_results.json").write_text(json.dumps({"summary": summary, "cases": rows}, indent=2))
    print("\n===== SUMMARY =====")
    for k, v in summary.items():
        print(f"{k:<26} {v}")
    print("\nDetails saved to eval_results.json")
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
