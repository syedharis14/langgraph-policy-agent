"""Score the whole agent with a live model. Needs an API key and makes paid calls.

uv run --env-file .env python evals/answers.py
"""

import os
import re
import statistics
import time
from datetime import date

from common import load_questions, save

from policy_agent.cli import DEFAULT_MODEL, default_agent


def has_facts(answer: str, facts: list[str]) -> bool:
    """Every fact must appear as a whole word. '|' separates accepted wordings."""
    return all(
        any(re.search(rf"(?<!\w){re.escape(o)}s?(?!\w)", answer, re.I) for o in fact.split("|"))
        for fact in facts
    )


def main() -> None:
    agent = default_agent()
    correct = cited = wrong = over_refused = refused_ok = answered_anyway = retried = errors = 0
    seconds, failures = [], []
    questions = load_questions()

    for q in questions:
        start = time.perf_counter()
        try:
            result = agent.invoke({"question": q["question"]})
        except Exception as error:  # one bad call must not lose the whole run
            errors += 1
            failures.append(f"- {q['question']} - error: {type(error).__name__}")
            continue
        seconds.append(time.perf_counter() - start)
        retried += result.get("drafts", 0) > 1

        if q["gold"] is None:
            refused_ok += result["refused"]
            answered_anyway += not result["refused"]
            ok = result["refused"]
        else:
            over_refused += result["refused"]
            ok = not result["refused"] and has_facts(result["answer"], q["must_contain"])
            correct += ok
            wrong += not ok and not result["refused"]
            cited += q["gold"] in {c.chunk_id for c in result["citations"]}
        if not ok:
            failures.append(f"- {q['question']} - got: {result['answer']}")

    answerable = sum(q["gold"] is not None for q in questions)
    unanswerable = len(questions) - answerable
    model = os.environ.get("POLICY_AGENT_MODEL", DEFAULT_MODEL)
    median = f"{statistics.median(seconds):.1f}s" if seconds else "n/a"
    save(
        "answers.md",
        "\n".join(
            [
                "# Answer results",
                "",
                f"Model: `{model}`. Date: {date.today()}. One run.",
                "",
                "| Measure | Result |",
                "|---|---|",
                f"| Answerable: contains the required facts | {correct}/{answerable} |",
                f"| Answerable: cites the expected section | {cited}/{answerable} |",
                f"| Answerable: answered without the required facts | {wrong}/{answerable} |",
                f"| Answerable: refused | {over_refused}/{answerable} |",
                f"| Unanswerable: correctly refused | {refused_ok}/{unanswerable} |",
                f"| Unanswerable: answered anyway | {answered_anyway}/{unanswerable} |",
                f"| Needed a second draft | {retried}/{len(questions)} |",
                f"| Errors | {errors}/{len(questions)} |",
                f"| Median time per question | {median} |",
                "",
                "Failures:",
                "",
                *(failures or ["None."]),
                "",
            ]
        ),
    )


if __name__ == "__main__":
    main()
