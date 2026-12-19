"""Deterministic checks on a drafted answer. No model is involved here."""

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from .corpus import Chunk

MIN_QUOTE_WORDS = 4


class Citation(BaseModel):
    chunk_id: str = Field(description="The id of the section, copied exactly.")
    quote: str = Field(description="A passage copied word for word from that section.")


class Draft(BaseModel):
    """An answer and the passages that support it."""

    answer: str = Field(description="A short, direct answer to the question.")
    citations: list[Citation] = Field(description="At least one supporting passage.")


def _clean(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return " ".join(text.lower().split()).strip(" .\"'")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}


def check_draft(draft: Draft, evidence: Sequence[Chunk], question: str) -> list[str]:
    """Return the problems found. An empty list means the answer may be shown."""
    if not draft.citations:
        return ["The answer has no citations."]

    by_id = {c.id: c for c in evidence}
    problems, cited_text = [], []
    for c in draft.citations:
        chunk = by_id.get(c.chunk_id)
        if chunk is None:
            problems.append(f"'{c.chunk_id}' is not one of the sections provided.")
            continue
        cited_text.append(f"{chunk.title} {chunk.effective} {chunk.text}")
        if len(c.quote.split()) < MIN_QUOTE_WORDS:
            problems.append(f"The quote from '{c.chunk_id}' is too short to support anything.")
        elif _clean(c.quote) not in _clean(chunk.text):
            problems.append(f"The quote from '{c.chunk_id}' does not appear in that section.")

    # Figures are where a fluent wrong answer does the most damage.
    unsupported = _numbers(draft.answer) - _numbers(" ".join(cited_text)) - _numbers(question)
    if unsupported:
        listed = ", ".join(sorted(unsupported))
        problems.append(f"These figures are not in the cited sections: {listed}.")
    return problems
