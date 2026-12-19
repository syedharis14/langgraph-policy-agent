"""Score retrieval on its own. Runs locally and needs no API key.

Searches with the raw question, so it measures the retriever without the agent's
query planning. The old-policy filter is lifted for questions labelled "history", a
decision the agent has to make for itself. Unanswerable questions have no right section
and are left out.
"""

from common import load_questions, save

from policy_agent.corpus import load_corpus
from policy_agent.retrieval import EMBEDDING_MODEL, Retriever, fastembed_embedder

K = 5


def main() -> None:
    questions = [q for q in load_questions() if q["gold"]]
    retriever = Retriever(load_corpus(), fastembed_embedder())

    rows, misses = [], []
    for mode in ("bm25", "dense", "hybrid"):
        for filtered in (False, True):
            ranks = []
            for q in questions:
                include_old = not filtered or q["kind"] == "history"
                found = retriever.search(
                    q["question"], K, include_superseded=include_old, mode=mode
                )
                ids = [c.id for c in found]
                ranks.append(ids.index(q["gold"]) + 1 if q["gold"] in ids else None)
                if mode == "dense" and filtered and ranks[-1] != 1:
                    misses.append(f"- {q['question']} (expected `{q['gold']}`)")
            n = len(ranks)
            hit1 = sum(r == 1 for r in ranks)
            hitk = sum(r is not None for r in ranks)
            mrr = sum(1 / r for r in ranks if r) / n
            label = "yes" if filtered else "no"
            rows.append(f"| {mode} | {label} | {hit1}/{n} | {hitk}/{n} | {mrr:.2f} |")

    save(
        "retrieval.md",
        "\n".join(
            [
                "# Retrieval results",
                "",
                f"{len(questions)} questions with a known answer section. "
                f"Embeddings: `{EMBEDDING_MODEL}`.",
                "",
                f"| Search | Hides old policies | Right section first | In top {K} | MRR@{K} |",
                "|---|---|---|---|---|",
                *rows,
                "",
                f"Not ranked first by dense search with the filter on ({len(misses)}):",
                "",
                *(misses or ["None."]),
                "",
            ]
        ),
    )


if __name__ == "__main__":
    main()
