"""Entry point: run single-agent and multi-agent systems on a complex query
and compare token usage between them.
"""

from __future__ import annotations

from multi_agent import run_multi_agent
from single_agent import ask_llm

COMPLEX_QUERY = (
    "Find the latest nominal GDP in USD for India and Germany, "
    "then calculate what percentage India's GDP is of Germany's."
)


def _print_result(label: str, result) -> None:
    print(f"\n=== {label} ===")
    print(result.answer)
    print(f"Token usage: {result.tokens:,} total tokens")
    print(f"Tool-call attempts: {result.attempts}")


def main() -> None:
    print("Running single-agent system...")
    single = ask_llm(COMPLEX_QUERY)

    print("\nRunning multi-agent system...")
    multi = run_multi_agent(COMPLEX_QUERY)

    print("\n\n========================================")
    print("TOKEN USAGE COMPARISON")
    print("========================================")
    print(f"{'System':<20} {'Total Tokens':>15} {'Tool Attempts':>15}")
    print("-" * 50)
    print(f"{'Single-agent':<20} {single.tokens:>15,} {single.attempts:>15}")
    print(f"{'Multi-agent':<20} {multi.tokens:>15,} {multi.attempts:>15}")
    diff = multi.tokens - single.tokens
    print("-" * 50)
    print(f"{'Difference':<20} {diff:>15,}")
    if diff > 0:
        print(f"Multi-agent used {diff:,} more tokens than single-agent.")
    elif diff < 0:
        print(f"Single-agent used {-diff:,} more tokens than multi-agent.")
    else:
        print("Both systems used the same number of tokens.")
    print("========================================\n")


if __name__ == "__main__":
    main()
