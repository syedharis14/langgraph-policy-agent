# langgraph-policy-agent

A question-answering agent for company policies, built with LangGraph. It answers with
quotes that have been checked against the source, or it refuses.

Policy questions are an awkward case for RAG. Old and new versions of a policy look almost
the same, a wrong figure sounds as confident as a right one, and some questions have no
answer in the documents. This project handles each of those on purpose and measures it.

## How it works

```mermaid
flowchart LR
    plan --> retrieve --> grade
    grade -- enough evidence --> draft --> verify
    grade -- not enough, 1 retry --> plan
    verify -- passed --> answer([answer + quotes])
    verify -- rejected, 1 retry --> draft
    grade -- still not enough --> refuse([refuse])
    verify -- rejected again --> refuse
```

| Step | Uses the model? | What it does |
|---|---|---|
| plan | yes | Rewrites the question as a search query and decides whether old policies are wanted |
| retrieve | no | Finds the closest sections by vector search |
| grade | yes | Picks the sections that help and says whether they are enough |
| draft | yes | Writes a short answer with word-for-word quotes |
| verify | no | Checks the quotes and figures in plain Python |

Design choices:

- **Plain code has the last word.** An answer is shown only if each quote appears in the
  section it cites and each figure appears in a cited section or in the question.
- **Replaced policies are hidden by a metadata filter.** They are searched only when the
  question asks about the past, so the model doesn't have to spot the newer version.
- **Loops are bounded.** At most two searches and two drafts, then it refuses.
- **Any LangChain chat model** with structured output should work. Embeddings run locally.

## Run it

You need [uv](https://docs.astral.sh/uv/) and an API key for a chat model.

```bash
uv sync
cp .env.example .env   # add your key
uv run --env-file .env policy-agent --trace "Can I fly business class to Tokyo?"
```

## Evaluation

The 42 questions in [evals/questions.jsonl](evals/questions.jsonl) are worded the way an
employee would ask, not the way the policy is written: 31 about current policy, 3 about
replaced policies, and 8 the documents can't answer.

### Retrieval, measured

Local embeddings (`bge-small-en-v1.5`), raw questions, 34 questions with a known section:

| Search | Hides old policies | Right section first | In top 5 | MRR@5 |
|---|---|---|---|---|
| BM25 | yes | 16/34 | 25/34 | 0.57 |
| Hybrid | yes | 23/34 | 30/34 | 0.75 |
| Dense | no | 26/34 | 34/34 | 0.86 |
| **Dense (default)** | **yes** | **32/34** | **34/34** | **0.96** |

- **Hybrid search lost.** I started with it as the default. The questions share few words with
  the policies ("broadband" against "home internet"), so BM25 mostly added noise. I switched
  the default to dense. On documents full of codes or part numbers I would test again.
- **Hiding old policies moved 6 more questions to first place.**
- This run lifts the filter using the question labels. The agent makes that decision itself.

Full table: [evals/results/retrieval.md](evals/results/retrieval.md). To reproduce it, with no
key needed:

```bash
uv run python evals/retrieval.py
```

### Full answers, not yet measured

This scores the whole agent with a live model: required facts, expected citation, correct
refusals and wrong answers. It makes up to 6 paid model calls per question and writes
`evals/results/answers.md`.

```bash
uv run --env-file .env python evals/answers.py
```

## Tests

```bash
uv run pytest
```

The tests use a scripted model, so they need no key or network. They cover both retry
loops, refusal, bad quotes, invented figures and the old-policy filter.

## Limits

- The policies are fictional and the set is small (37 sections). Scores here will not carry
  over to a large document set.
- I wrote both the documents and the questions, which makes the test easier than real use.
- The verify step checks quotes and figures written as digits. It can't tell whether a
  quote really supports the sentence next to it.

## License

MIT
