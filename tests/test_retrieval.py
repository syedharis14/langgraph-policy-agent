import json
from pathlib import Path

import pytest

from policy_agent.corpus import parse_document

QUESTIONS = Path(__file__).parents[1] / "evals" / "questions.jsonl"


def test_chunk_ids_are_unique(chunks):
    assert len({c.id for c in chunks}) == len(chunks)


def test_superseded_sections_are_hidden_by_default(retriever):
    query = "annual leave days full-time employees"
    assert all(c.status == "current" for c in retriever.search(query, k=50))
    everything = retriever.search(query, k=50, include_superseded=True)
    assert any(c.status == "superseded" for c in everything)


@pytest.mark.parametrize("mode", ["hybrid", "bm25", "dense"])
def test_finds_an_obvious_match(retriever, mode):
    found = retriever.search("nightly hotel limit", k=3, mode=mode)
    assert "travel-2026#hotels" in [c.id for c in found]


def test_document_without_front_matter_is_rejected():
    with pytest.raises(ValueError, match="front matter"):
        parse_document("bad", "## Heading\n\ntext")


def test_eval_questions_point_at_real_sections(chunks):
    ids = {c.id for c in chunks}
    rows = [json.loads(line) for line in QUESTIONS.read_text().splitlines()]
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert (r["gold"] is None) == (r["kind"] == "unanswerable")
        assert r["gold"] is None or r["gold"] in ids
