"""Synthetic order database plus storage for returns and support tickets (JSON files)."""
import json
import os
import random
import uuid
from datetime import date, datetime, timedelta

from app import config

ORDERS_FILE = config.DATA_DIR / "orders.json"
RETURNS_FILE = config.DATA_DIR / "returns.json"
TICKETS_FILE = config.DATA_DIR / "tickets.json"

PRODUCTS = [
    ("Wireless Earbuds", "electronics", 4500), ("Smart Watch", "electronics", 12000),
    ("Power Bank 20000mAh", "electronics", 5200), ("Cotton Kurta", "clothing", 2800),
    ("Running Shoes", "footwear", 7500), ("Steam Iron", "appliances", 6200),
    ("Phone Cover", "accessories", 900), ("USB-C Cable", "accessories", 650),
    ("Backpack", "bags", 3900), ("Face Serum", "cosmetics", 1800),
]
CITIES = ["Lahore", "Karachi", "Islamabad", "Faisalabad", "Multan", "Peshawar"]
STATUSES = ["processing", "dispatched", "in_transit", "delivered", "delivered", "cancelled"]


def _generate_orders() -> list:
    rng = random.Random(7)
    names = ["ali", "sara", "usman", "ayesha", "hamza", "fatima", "bilal", "hira", "omar", "zainab"]
    orders = []
    for i in range(40):
        name = names[i % len(names)]
        product, category, price = rng.choice(PRODUCTS)
        qty = rng.randint(1, 2)
        placed = date.today() - timedelta(days=rng.randint(3, 30))  # relative to first run, so return windows stay realistic
        status = rng.choice(STATUSES)
        orders.append({
            "order_id": f"ORD-{1001 + i}",
            "email": f"{name}{i}@example.com",
            "customer": name.title(),
            "city": rng.choice(CITIES),
            "items": [{"product": product, "category": category, "qty": qty, "price_pkr": price}],
            "total_pkr": price * qty + (0 if price * qty >= 3000 else 200),
            "payment": rng.choice(["card", "cod", "jazzcash", "easypaisa"]),
            "placed_on": placed.isoformat(),
            "status": status,
            "tracking_no": f"TCS{rng.randint(10**8, 10**9 - 1)}" if status in ("dispatched", "in_transit", "delivered") else None,
            "delivered_on": (placed + timedelta(days=rng.randint(2, 5))).isoformat() if status == "delivered" else None,
        })
    return orders


def _read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def _write(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def load_orders() -> list:
    if not ORDERS_FILE.exists():
        _write(ORDERS_FILE, _generate_orders())
    return _read(ORDERS_FILE, [])


def find_order(order_id: str):
    oid = order_id.strip().upper()
    if not oid.startswith("ORD-"):
        oid = f"ORD-{oid.lstrip('#')}"
    return next((o for o in load_orders() if o["order_id"] == oid), None)


def add_return(record: dict) -> dict:
    returns = _read(RETURNS_FILE, [])
    record = {"return_id": f"RET-{uuid.uuid4().hex[:6].upper()}", "created_at": datetime.now().isoformat(timespec="seconds"), **record}
    returns.append(record)
    _write(RETURNS_FILE, returns)
    return record


def find_returns(order_id: str) -> list:
    return [r for r in _read(RETURNS_FILE, []) if r["order_id"] == order_id]


def add_ticket(summary: str, conversation: list, reason: str) -> dict:
    tickets = _read(TICKETS_FILE, [])
    ticket = {"ticket_id": f"TCK-{uuid.uuid4().hex[:6].upper()}", "created_at": datetime.now().isoformat(timespec="seconds"),
              "reason": reason, "summary": summary, "conversation": conversation[-6:], "status": "open"}
    tickets.append(ticket)
    _write(TICKETS_FILE, tickets)
    return ticket
