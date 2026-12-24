"""Restaurant AI Agent — LangGraph + Groq.

An end-to-end restaurant ordering state machine with three tools:
Take Order -> Cook -> Serve. Only food/restaurant queries are handled;
off-topic requests are refused. Order retries are capped at 3, after
which the order is canceled. Serve failures (dropped plate) route back
to Cook rather than ending on a failed serve.

Run:
    uv run restraunt_agent.py

Environment:
    GROQ_API_KEY      Groq API key (optional; a deterministic mock is used
                      when missing so the agent still runs).
    GROQ_MODEL        Groq model name (default: openai/gpt-oss-120b).
    RESTAURANT_FAIL_COOK   set to "1" to force a cook failure.
    RESTAURANT_FAIL_SERVE  set to "1" to force a dropped-plate serve failure once.
"""

from __future__ import annotations

import os
from typing import TypedDict

from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import END, StateGraph

load_dotenv()

MAX_RETRIES = 3

MENU: dict[str, dict] = {
    "paneer butter masala": {"price": 220.0, "available_qty": 5},
    "paneer bhurji": {"price": 200.0, "available_qty": 5},
    "chicken biryani": {"price": 260.0, "available_qty": 3},
    "masala dosa": {"price": 110.0, "available_qty": 8},
    "veggie burger": {"price": 140.0, "available_qty": 4},
    "cold coffee": {"price": 90.0, "available_qty": 10},
}

FOOD_KEYWORDS = (
    "order", "food", "dish", "eat", "hungry", "menu", "qty", "quantity",
    "paneer", "biryani", "dosa", "burger", "coffee", "serve", "cook",
)


class State(TypedDict):
    user_query: str
    dish: str | None
    quantity: int | None
    menu: dict
    retry_count: int
    max_retries: int
    order_status: str
    cook_status: str
    serve_status: str
    serve_attempts: int
    final_message: str
    next_action: str
    should_end: bool


def _llm(system: str, user: str) -> str:
    """Call Groq chat completions; fall back to a deterministic mock."""
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        try:
            client = Groq(api_key=api_key)
            response = client.chat.completions.create(
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.2,
            )
            return response.choices[0].message.content or ""
        except Exception:
            pass  # API unavailable — fall through to the mock below
    return _mock_llm(system, user)


def _mock_llm(system: str, user: str) -> str:
    """Deterministic stand-in so the agent runs without a Groq key."""
    text = user.lower()
    system_l = system.lower()
    if "router" in system_l or "classify" in system_l:
        text_l = text.lower()
        off_topic_signals = (
            "capital", "president", "prime minister", "who is", "what is",
            "how to", "python", "code", "javascript", "java", "c++", "ruby",
            "image", "picture", "generate", "draw", "write a poem", "story",
            "weather", "stock", "bitcoin", "crypto",
        )
        has_food = any(k in text_l for k in FOOD_KEYWORDS)
        has_off_topic = any(sig in text_l for sig in off_topic_signals)
        # Only refuse queries that are clearly non-food and contain no food hint.
        if has_off_topic and not has_food:
            return (
                '{"food_related": false, '
                '"message": "I can only help with food orders from our menu."}'
            )
        return '{"food_related": true}'
    if "extract" in system_l or "take order" in system_l:
        dish = None
        for name in MENU:
            if name in text:
                dish = name
                break
        qty = 1
        for word in text.split():
            if word.isdigit():
                qty = int(word)
                break
        return f'{{"dish": {dish!r}, "quantity": {qty}}}'
    return "{}"


def initial_state(user_query: str) -> dict:
    return {
        "user_query": user_query,
        "dish": None,
        "quantity": None,
        "menu": MENU,
        "retry_count": 0,
        "max_retries": MAX_RETRIES,
        "order_status": "pending",
        "cook_status": "pending",
        "serve_status": "pending",
        "serve_attempts": 0,
        "final_message": "",
        "next_action": "",
        "should_end": False,
    }


# ---------------- Nodes ----------------


def router(state: State) -> dict:
    """Classify the query as food-related or off-topic via the LLM."""
    system = (
        "You are a restaurant router. Classify the user's message. "
        "Reply with JSON only: {\"food_related\": true} if it is about "
        "ordering food, otherwise {\"food_related\": false, "
        "\"message\": \"<polite refusal>\"}."
    )
    raw = _llm(system, state["user_query"])
    food_related = '"food_related": true' in raw.lower()
    if food_related:
        return {"next_action": "take_order", "should_end": False}

    msg = "I can only help with food orders from our menu."
    start = raw.find('"message":')
    if start != -1:
        endq = raw.find('"', start + 11)
        if endq != -1:
            msg = raw[start + 11:endq]
    return {
        "next_action": "end",
        "should_end": True,
        "final_message": msg,
    }


def take_order(state: State) -> dict:
    """Extract dish + quantity from the query and validate against the menu."""
    system = (
        "You are a restaurant order taker. From the user's message extract "
        "the dish name and quantity. Reply with JSON only: "
        "{\"dish\": \"<dish name or null>\", \"quantity\": <int>}."
    )
    raw = _llm(system, state["user_query"])

    dish = None
    quantity = 1
    dish_key = raw.find('"dish":')
    if dish_key != -1:
        colon = raw.find(':', dish_key)
        val = raw[colon + 1:].strip()
        if val.startswith('"'):
            endq = val.find('"', 1)
            dish = val[1:endq] if endq != -1 else val[1:]
    qty_key = raw.find('"quantity":')
    if qty_key != -1:
        colon = raw.find(':', qty_key)
        val = raw[colon + 1:].strip().split(",")[0].split("}")[0].strip()
        if val.lstrip("-").isdigit():
            quantity = int(val)

    menu = state["menu"]
    key = (dish or "").strip().lower()
    available = menu[key]["available_qty"] if key in menu else None
    price = menu[key]["price"] if key in menu else None

    if not key or key not in menu:
        return {
            "dish": dish,
            "quantity": quantity,
            "order_status": "failed",
            "final_message": (
                f"Sorry, '{dish}' is not on our menu. "
                f"Available: {', '.join(sorted(menu))}."
            ),
            "next_action": "end",
        }
    if available is not None and quantity > available:
        return {
            "dish": dish,
            "quantity": quantity,
            "order_status": "failed",
            "final_message": (
                f"Sorry, only {available} {key}(s) available. "
                f"Please reduce your quantity."
            ),
            "next_action": "end",
        }

    return {
        "dish": dish,
        "quantity": quantity,
        "order_status": "success",
        "final_message": (
            f"Order taken: {quantity} x {dish} @ ₹{price} each "
            f"(total ₹{price * quantity}). Sending to the kitchen..."
        ),
        "next_action": "cook",
    }


def cook(state: State) -> dict:
    """Prepare the dish. Failure can be forced via RESTAURANT_FAIL_COOK."""
    if os.getenv("RESTAURANT_FAIL_COOK", "0") == "1":
        return {
            "cook_status": "failed",
            "order_status": "failed",
            "final_message": (
                "Kitchen issue: we ran out of ingredients. "
                "Please place a new order."
            ),
            "next_action": "end",
        }
    return {
        "cook_status": "success",
        "final_message": (
            f"Your {state['quantity']} x {state['dish']} is being cooked."
        ),
        "next_action": "serve",
    }


def serve(state: State) -> dict:
    """Deliver the food. A dropped plate routes back to Cook.

    On a successful serve, the ordered quantity is removed from the menu
    so the available stock updates in real time.
    """
    attempts = state.get("serve_attempts", 0) + 1
    if os.getenv("RESTAURANT_FAIL_SERVE", "0") == "1" and attempts == 1:
        return {
            "serve_status": "failed",
            "serve_attempts": attempts,
            "final_message": (
                "Oops, we dropped a plate! Sending it back to the kitchen."
            ),
            "next_action": "cook",
        }

    dish = (state.get("dish") or "").strip().lower()
    qty = state.get("quantity") or 0
    menu = state.get("menu", {})
    if dish in menu:
        menu[dish]["available_qty"] = max(0, menu[dish]["available_qty"] - qty)

    return {
        "serve_status": "success",
        "serve_attempts": attempts,
        "final_message": (
            f"Order served! Enjoy your {qty} x {dish.title()}. "
            f"Bon appétit!"
        ),
        "next_action": "end",
    }


def end_node(state: State) -> dict:
    """Terminal node: surface the final message."""
    return {"should_end": True}


# ---------------- Routing ----------------


def route_router(state: State) -> str:
    return state.get("next_action", "end")


def route_order(state: State) -> str:
    nxt = state.get("next_action", "end")
    if nxt == "cook":
        return "cook"
    if nxt == "retry":
        if state.get("retry_count", 0) > state.get("max_retries", MAX_RETRIES):
            return "end"
        return "take_order"
    return "end"


def route_cook(state: State) -> str:
    return state.get("next_action", "end")


def route_serve(state: State) -> str:
    return state.get("next_action", "end")


def route_end(state: State) -> str:
    return "end"


# ---------------- Graph ----------------


builder = StateGraph(State)
builder.add_node("router", router)
builder.add_node("take_order", take_order)
builder.add_node("cook", cook)
builder.add_node("serve", serve)
builder.add_node("end", end_node)

builder.set_entry_point("router")

builder.add_conditional_edges(
    "router", route_router,
    {"take_order": "take_order", "end": "end"},
)
builder.add_conditional_edges(
    "take_order", route_order,
    {"cook": "cook", "take_order": "take_order", "end": "end"},
)
builder.add_conditional_edges(
    "cook", route_cook,
    {"serve": "serve", "end": "end"},
)
builder.add_conditional_edges(
    "serve", route_serve,
    {"cook": "cook", "end": "end"},
)
builder.add_conditional_edges(
    "end", route_end,
    {"end": END},
)

graph = builder.compile()


# ---------------- Demo ----------------


def run(state: dict) -> dict:
    return graph.invoke(state)


def menu_card(menu: dict) -> str:
    lines = ["Menu (name - price - available qty):"]
    for name, info in menu.items():
        lines.append(
            f"  {name.title()} - ₹{info['price']} - {info['available_qty']}"
        )
    lines.append("Type your order like: 2 paneer bhurji")
    lines.append("Type 'quit' to exit.")
    return "\n".join(lines)


def parse_order(text: str):
    """Return (dish, quantity) or (None, None) if it can't be parsed."""
    text = text.strip()
    if text.lower() in ("quit", "exit", "q"):
        return None, None
    words = text.split()
    qty = 1
    for word in words:
        if word.isdigit():
            qty = int(word)
            break
    dish = " ".join(w for w in words if not w.isdigit()).strip()
    return dish or None, qty


def run_interactive() -> None:
    """Interactive CLI: show menu card, take orders, serve, loop on y/n.

    Each order gets up to MAX_RETRIES attempts; after that the order is
    canceled ("request cannot be served"). A successful serve decrements
    the dish's available quantity in the live menu card.
    """
    import copy

    menu = copy.deepcopy(MENU)
    print(menu_card(menu))

    while True:
        try:
            text = input("\nGive your order: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        dish, qty = parse_order(text)
        if dish is None:
            print("Goodbye!")
            break

        # Ordering attempt loop (max MAX_RETRIES tries). A failed order
        # asks the customer for a new order instead of retrying blindly.
        attempts = 0
        served = False
        refused = False  # router refused an off-topic query
        while attempts < MAX_RETRIES:
            state = initial_state(f"{qty} {dish}")
            state["menu"] = menu
            attempts += 1

            try:
                result = run(state)
            except Exception as exc:  # LangGraph / Groq hiccup
                print(f"Something went wrong: {exc}\n")
                print(menu_card(menu))
                break

            state["menu"] = result.get("menu", menu)  # stock may have changed
            menu = state["menu"]
            print(result.get("final_message", ""))
            status = (
                f"(order={result.get('order_status')}, "
                f"cook={result.get('cook_status')}, "
                f"serve={result.get('serve_status')})"
            )
            print(status)

            order_status = result.get("order_status")

            if order_status == "success":
                served = True
                break  # served — exit the attempt loop

            if order_status == "pending":
                # Router refused (off-topic query) — not a retryable order.
                refused = True
                break

            # Order failed (dish missing / insufficient qty).
            if attempts >= MAX_RETRIES:
                print(
                    "Sorry, we couldn't take your order after multiple "
                    "attempts. Your request cannot be served."
                )
                break

            # Ask the customer to give a new order instead of auto-retrying.
            while True:
                try:
                    retry_input = input(
                        "Would you like to try a different order? (y/n): "
                    ).strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print("\nGoodbye!")
                    return
                if retry_input in ("y", "yes"):
                    break
                if retry_input in ("n", "no", "quit", "exit"):
                    break
                print("Please answer y or n.")

            if retry_input in ("n", "no", "quit", "exit"):
                break  # customer gave up on this ordering attempt

            # Prompt for a fresh order and retry.
            try:
                text = input("Give your order: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                return
            dish, qty = parse_order(text)
            if dish is None:
                print("Goodbye!")
                return

        if served or refused:
            # Go to the "order something else?" prompt below.
            pass
        else:
            # Exhausted attempts or customer gave up — show menu again.
            print(menu_card(menu))

        # Ask whether to start a brand-new ordering session.
        while True:
            try:
                again = input(
                    "Would you like to order something else (y/n)? "
                ).strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                return
            if again in ("y", "yes"):
                print(menu_card(menu))
                break
            if again in ("n", "no", "quit", "exit"):
                print("Thank you! Come back soon.")
                return
            print("Please answer y or n.")


def main() -> None:
    run_interactive()


if __name__ == "__main__":
    main()
