# Retrieval results

34 questions with a known answer section. Embeddings: `BAAI/bge-small-en-v1.5`.

| Search | Hides old policies | Right section first | In top 5 | MRR@5 |
|---|---|---|---|---|
| bm25 | no | 13/34 | 23/34 | 0.50 |
| bm25 | yes | 16/34 | 25/34 | 0.57 |
| dense | no | 26/34 | 34/34 | 0.86 |
| dense | yes | 32/34 | 34/34 | 0.96 |
| hybrid | no | 19/34 | 29/34 | 0.67 |
| hybrid | yes | 23/34 | 30/34 | 0.75 |

Not ranked first by dense search with the filter on (2):

- My claim is for $3,200. Who can sign it off? (expected `expenses-2026#approval-limits`)
- Can I just sign up for a $9 a month app? (expected `purchasing-2026#software-subscriptions`)
