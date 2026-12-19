from conftest import ScriptedModel

from policy_agent.graph import REFUSAL, Grade, SearchPlan, build_graph
from policy_agent.guardrails import Citation, Draft

MEALS = "expenses-2026#meals"
PLAN = SearchPlan(query="daily meal limit travelling", wants_history=False)
ENOUGH = Grade(relevant_ids=[MEALS], sufficient=True)
NOT_ENOUGH = Grade(relevant_ids=[], sufficient=False)
GOOD = Draft(
    answer="You can claim up to $65 per day.",
    citations=[Citation(chunk_id=MEALS, quote="can claim up to $65 per day for meals")],
)
WRONG_FIGURE = GOOD.model_copy(update={"answer": "You can claim up to $75 per day."})


def ask(retriever, *outputs):
    model = ScriptedModel(*outputs)
    result = build_graph(model, retriever).invoke({"question": "What is the daily meal limit?"})
    assert not model.outputs, "the agent stopped before using every scripted output"
    return result, model


def test_answers_with_a_checked_citation(retriever):
    result, _ = ask(retriever, PLAN, ENOUGH, GOOD)
    assert result["answer"] == GOOD.answer
    assert result["citations"] == GOOD.citations
    assert result["refused"] is False


def test_searches_again_when_evidence_is_thin(retriever):
    second = SearchPlan(query="meals per day", wants_history=False)
    result, model = ask(retriever, PLAN, NOT_ENOUGH, second, ENOUGH, GOOD)
    assert result["tried"] == [PLAN.query, second.query]
    assert PLAN.query in model.prompts[2]
    assert result["refused"] is False


def test_refuses_without_drafting_when_nothing_is_found(retriever):
    result, _ = ask(retriever, PLAN, NOT_ENOUGH, PLAN, NOT_ENOUGH)
    assert result["answer"] == REFUSAL
    assert result["refused"] is True
    assert "draft" not in result


def test_rejected_draft_gets_one_retry_with_the_reason(retriever):
    result, model = ask(retriever, PLAN, ENOUGH, WRONG_FIGURE, GOOD)
    assert "75" in model.prompts[-1]
    assert result["answer"] == GOOD.answer


def test_never_shows_an_answer_that_keeps_failing(retriever):
    result, _ = ask(retriever, PLAN, ENOUGH, WRONG_FIGURE, WRONG_FIGURE)
    assert result["answer"] == REFUSAL
    assert result["citations"] == []


def test_grader_cannot_approve_a_section_that_was_not_retrieved(retriever):
    invented = Grade(relevant_ids=["made-up#section"], sufficient=True)
    result, _ = ask(retriever, PLAN, invented, PLAN, invented)
    assert result["refused"] is True


def test_old_policies_are_only_searched_on_request(retriever):
    result, _ = ask(retriever, PLAN, ENOUGH, GOOD)
    assert {c.status for c in result["retrieved"]} == {"current"}

    old_meals = "expenses-2024#meals"
    old_plan = SearchPlan(query="2024 meals per day", wants_history=True)
    old_answer = Draft(
        answer="It was $50 per day.",
        citations=[Citation(chunk_id=old_meals, quote="can claim up to $50 per day for meals")],
    )
    old_grade = Grade(relevant_ids=[old_meals], sufficient=True)
    result, _ = ask(retriever, old_plan, old_grade, old_answer)
    assert result["answer"] == old_answer.answer
