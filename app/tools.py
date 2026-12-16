"""Tools for the order agent. Every tool verifies the customer (order ID + email) first."""
import json
from datetime import date

from langchain_core.tools import tool

from app import store

RETURN_DAYS = {"electronics": 7}
DEFAULT_RETURN_DAYS = 14
NON_RETURNABLE = {"cosmetics"}


def _out(payload) -> str:
    return json.dumps(payload, default=str)


def _verified(order_id: str, email: str):
    order = store.find_order(order_id)
    if not order:
        return None, _out({"error": f"No order found with ID {order_id}."})
    if order["email"].lower() != email.strip().lower():
        return None, _out({"error": "Verification failed: the email does not match this order."})
    return order, None


@tool
def get_order_status(order_id: str, email: str) -> str:
    """Get the status, items, total and dates of an order. Needs the order ID (e.g. ORD-1005)
    and the email address used for the order."""
    order, err = _verified(order_id, email)
    if err:
        return err
    return _out({k: order[k] for k in ("order_id", "status", "items", "total_pkr", "payment", "placed_on", "delivered_on", "city")})


@tool
def track_shipment(order_id: str, email: str) -> str:
    """Get the courier tracking number and delivery progress of an order. Needs order ID and email."""
    order, err = _verified(order_id, email)
    if err:
        return err
    if not order["tracking_no"]:
        return _out({"order_id": order["order_id"], "status": order["status"], "message": "Not dispatched yet, so no tracking number."})
    return _out({"order_id": order["order_id"], "status": order["status"], "courier": "TCS", "tracking_no": order["tracking_no"],
                 "delivered_on": order["delivered_on"]})


@tool
def request_return(order_id: str, email: str, reason: str) -> str:
    """Start a return for a delivered order. Needs order ID, email and the reason for the return.
    Checks the return window and return rules before creating the request."""
    order, err = _verified(order_id, email)
    if err:
        return err
    if order["status"] != "delivered":
        return _out({"error": f"Only delivered orders can be returned. This order is '{order['status']}'."})
    if store.find_returns(order["order_id"]):
        return _out({"error": "A return has already been requested for this order."})
    item = order["items"][0]
    if item["category"] in NON_RETURNABLE:
        return _out({"error": f"{item['product']} ({item['category']}) cannot be returned under the returns policy."})
    window = RETURN_DAYS.get(item["category"], DEFAULT_RETURN_DAYS)
    days = (date.today() - date.fromisoformat(order["delivered_on"])).days
    if days > window:
        return _out({"error": f"The {window}-day return window ended {days - window} day(s) ago."})
    rec = store.add_return({"order_id": order["order_id"], "product": item["product"], "reason": reason, "status": "pickup_scheduled"})
    return _out({"message": "Return created. A courier will collect the item within 3 working days.", "return": rec})


ORDER_TOOLS = [get_order_status, track_shipment, request_return]
