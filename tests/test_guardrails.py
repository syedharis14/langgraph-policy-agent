import pytest

from policy_agent.guardrails import Citation, Draft, check_draft

QUOTE = "Anything above $5,000 goes to the finance director"
LIMITS = "expenses-2026#approval-limits"


def check(chunks, answer, quote=QUOTE, chunk_id=LIMITS, question="Who approves it?"):
    draft = Draft(answer=answer, citations=[Citation(chunk_id=chunk_id, quote=quote)])
    return check_draft(draft, [c for c in chunks if c.id == LIMITS], question)


def test_accepts_supported_answer(chunks):
    assert check(chunks, "The finance director, for claims above $5,000.") == []


def test_number_format_does_not_matter(chunks):
    assert check(chunks, "The finance director, above $5000.") == []


def test_numbers_from_the_question_are_allowed(chunks):
    answer = "The finance director must approve $7,250."
    assert check(chunks, answer, question="Who approves $7,250?") == []
    assert check(chunks, answer) != []


@pytest.mark.parametrize(
    "bad, reason",
    [
        ({"quote": "The finance director approves everything above that"}, "does not appear"),
        ({"quote": "finance director"}, "too short"),
        ({"chunk_id": "expenses-2024#approval-limits"}, "not one of the sections"),
    ],
)
def test_rejects_bad_citations(chunks, bad, reason):
    problems = check(chunks, "The finance director.", **bad)
    assert any(reason in p for p in problems)


def test_rejects_missing_citations(chunks):
    assert check_draft(Draft(answer="Yes.", citations=[]), chunks, "?") != []
