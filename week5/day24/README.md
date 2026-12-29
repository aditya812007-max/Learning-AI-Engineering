# Day 24 — Single-Agent vs Multi-Agent Comparison

A comparison of two agent systems built with [Groq](https://groq.com/) and [Tavily](https://tavily.com/):

1. **Single-agent system** — one Groq LLM with two tools (Tavily web search, calculator). A single `ask_llm` function lets the LLM decide which tool to call, limited to 5 tool-call attempts.
2. **Multi-agent system** — three `ask` functions:
   - **ask_manager** — decides which helper LLM to use (no tools of its own).
   - **ask_search** — web search via Tavily.
   - **ask_math** — calculation via the calculator tool.

The manager logs each helper response to `notes.markdown`. Both systems report aggregate token usage so you can compare which system uses more tokens.

## Files

| File | Purpose |
|------|---------|
| `main.py` | Entry point: runs both systems on a complex query and prints a token-usage comparison table. |
| `single_agent.py` | Single-agent implementation (`ask_llm`). |
| `multi_agent.py` | Multi-agent implementation (`ask_manager`, `ask_search`, `ask_math`). |
| `tools.py` | Shared tools: `tavily_search()` and `calculate()`. |
| `prompt.md` | Original task prompt describing the system requirements. |
| `notes.markdown` | Created at runtime by the multi-agent manager (not committed). |

## Setup

```powershell
# Create and activate a virtual environment
uv venv --python 3.14
.venv\Scripts\activate.ps1

# Install dependencies
uv add groq requests

# Copy the .env from the repo root (contains GROQ_API_KEY and TAVILY)
# Then run:
python main.py
```

## Environment variables

Create a `.env` in the repo root (or next to this folder) with:

```ini
GROQ_API_KEY=your_groq_api_key
TAVILY=your_tavily_api_key
```

`GROQ_MODEL` is optional — it defaults to `openai/gpt-oss-20b`. Set it to any Groq model your key has access to:

```powershell
$env:GROQ_MODEL="llama-3.3-70b-versatile"
```

## Comparison query

Both systems run on:

> "Find the latest nominal GDP in USD for India and Germany, then calculate what percentage India's GDP is of Germany's."

This forces both tools (search ×2, calculate ×1) with more than one tool call, enabling a fair token-usage comparison between single-agent and multi-agent designs.

## Output

`main.py` prints each system's answer, token usage, and tool-call attempts, followed by a comparison table:

```
========================================
TOKEN USAGE COMPARISON
========================================
System             Total Tokens  Tool Attempts
--------------------------------------------------
Single-agent             1,234              3
Multi-agent              2,345              5
--------------------------------------------------
Difference                 1,111
Multi-agent used 1,111 more tokens than single-agent.
========================================
```

## Notes

- `.env` and `.venv/` are gitignored — never commit API keys or the virtual environment.
- `notes.markdown` is generated at runtime by the multi-agent manager.
