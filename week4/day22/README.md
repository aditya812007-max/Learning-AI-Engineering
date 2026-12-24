# day22 — Restaurant AI Agent

Week 4 mini project: an end-to-end Restaurant AI Agent built with **LangGraph** +
**Groq** (LLM), with three tools: **Take Order → Cook → Serve**.

## Project structure

```
week4/day22/
├── .python-version        # Python 3.14 (uv)
├── pyproject.toml         # PEP 621 manifest + deps (uv-managed)
├── README.md
└── restraunt_agent.py     # LangGraph state machine + demo
```

## How it works

Shared state (`State` TypedDict) flows through five nodes:

1. **router** — LLM classifies the user's message as food-related or
   off-topic. Off-topic queries (capital cities, coding, image generation,
   …) are refused and the flow ends — they are never answered.
2. **take_order** — LLM extracts dish + quantity; validates against the
   menu (dish, price, available quantity). Missing dish or insufficient
   quantity → order fails → retry. Max **3 retries**, then the order is
   canceled ("request cannot be served").
3. **cook** — prepares the dish. Unexpected kitchen failure reports back
   via the LLM for a new selection/order.
4. **serve** — delivers the food. A dropped plate (serve failure) routes
   back to **Cook** instead of ending on a failed serve. On a successful
   serve, the ordered quantity is removed from the live menu so stock
   updates in real time.
5. **end** — terminal node that surfaces the final message to the human.

The Groq client is initialized lazily from `GROQ_API_KEY`. When the key is
absent (or the API is unreachable) a deterministic mock LLM is used, so the
agent runs and every path is verifiable without an API key.

## Menu (hardcoded — stock updates live)

| Dish | Price | Available qty |
|---|---|---|
| paneer butter masala | ₹220 | 5 |
| paneer bhurji | ₹200 | 5 |
| chicken biryani | ₹260 | 3 |
| masala dosa | ₹110 | 8 |
| veggie burger | ₹140 | 4 |
| cold coffee | ₹90 | 10 |

## Run

```bash
cd week4/day22
uv sync            # install deps (first time)
uv run restraunt_agent.py
```

## Interactive CLI example

```
Menu (name - price - available qty):
  Paneer Butter Masala - ₹220 - 5
  Paneer Bhurji - ₹200 - 5
  ...
Type your order like: 2 paneer bhurji
Type 'quit' to exit.

Give your order: 4 paneer bhurji
Order taken: 4 x paneer bhurji @ ₹200 each (total ₹800). Sending to the kitchen...
Your 4 x paneer bhurji is being cooked.
Order served! Enjoy your 4 x Paneer Bhurji. Bon appétit!
(order=success, cook=success, serve=success)
Would you like to order something else (y/n)? y

Menu (name - price - available qty):
  ...
  Paneer Bhurji - ₹200 - 1        <- stock decremented
  ...

Give your order: 2 paneer bhurji
Sorry, only 1 paneer bhurji available. Please reduce your quantity.
Would you like to try a different order? (y/n): y
Give your order: 1 paneer bhurji
Order served! ... (bon appétit)
Would you like to order something else (y/n)? n
Thank you! Come back soon.
```

If a dish is missing/out of stock 3 times (or the customer declines to retry),
the order is canceled: *"Your request cannot be served."*

Force failures for testing: `RESTAURANT_FAIL_COOK=1` (kitchen issue) or
`RESTAURANT_FAIL_SERVE=1` (dropped plate → back to Cook → served again).

## Conventions

Follows the repo's established day-project layout (see `week4/day17` and
`week4/day21`): PEP 621 `[project]` table, `readme = "README.md"`,
`requires-python = ">=3.14"`, uv-managed (`.python-version`), no
`requirements.txt`. LangGraph graph pattern matches
`week4/day21/langraph.py`; Groq client pattern matches `week4/day17`.
