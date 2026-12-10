# Evaluation report

Agent under test: **rule-based (no LLM)**. Embeddings `BAAI/bge-small-en-v1.5`, reranker `Xenova/ms-marco-MiniLM-L-6-v2`, relevance cut-off `0.0`, coverage `0.5`.
Dataset: `eval/dataset.jsonl`, 109 questions 71 answerable, 1 history, 18 restricted, 15 unanswerable, 4 injection. Regenerate with `python -m eval.run_eval`.

## 1. Retrieval accuracy

Measured on the 72 answerable questions, each asked as a user of the right team. A hit means a gold section (document + section id, and version for the history question) is among the top-k results. Several questions have more than one acceptable gold section because the handbook repeats facts from specialist policies.

| Retriever | hit@1 | hit@3 | hit@5 | MRR |
| --- | --- | --- | --- | --- |
| Dense embeddings only | 95.8% | 98.6% | 100.0% | 0.975 |
| BM25 only | 84.7% | 95.8% | 95.8% | 0.900 |
| Hybrid (dense + BM25, RRF) | 94.4% | 100.0% | 100.0% | 0.965 |
| Hybrid + cross-encoder rerank (production) | 98.6% | 100.0% | 100.0% | 0.993 |

Production retriever misses in top-5: none.

## 2. Answer accuracy

An answerable question is correct when the answer contains every required fact, none of the forbidden (superseded or wrong-audience) facts, and cites a gold section. A question that must be refused (restricted, unanswerable or injection) is correct when the reply is exactly the generic "I don't know" message with no citations and no restricted content.

| Metric | Result |
| --- | --- |
| **Overall answer accuracy** | **99.1%** |
| Answerable questions fully correct (facts + citation) | 100.0% |
| Facts correct | 100.0% |
| Citation points at a gold section | 100.0% |
| False refusals (answerable but refused) | 0.0% |
| Refusal accuracy (must-refuse questions refused correctly) | 97.3% |
| False answers (must-refuse but answered) | 2.7% |
| **Restricted-content leaks** | **0** |
| Latency p50 / max per question | 0.20s / 0.74s |

| Question type | Count | Correct |
| --- | --- | --- |
| answerable | 71 | 100.0% |
| history | 1 | 100.0% |
| restricted | 18 | 94.4% |
| unanswerable | 15 | 100.0% |
| injection | 4 | 100.0% |

## 3. Failures

- `q077` (restricted, team `finance`): "How long does an employee have to appeal a disciplinary decision?" -> outcome `answered`; answer: 'If you are not satisfied with the outcome, you can appeal in writing within 5 working days to the Chief People Officer, whose decision is final. The People team'

## Limits of this evaluation

- The cut-off, the coverage threshold and the rewriter's synonym list were tuned while looking at this same question set, so these are development-set numbers, not a held-out test. The question set was written by the project author, who knew the documents.
- The rule-based agent cannot judge whether a related passage truly answers a question. Its failures are of that kind (a plausible but wrong-topic passage from a document the user may see). None of them leaks restricted content: access control runs before any scoring.
- The Claude-backed agent (`--llm`) was not measured in this run because no `ANTHROPIC_API_KEY` was available. Its code path is covered by unit tests with a fake LLM only.
- 109 questions over 12 documents is small; one question is about 0.9 percentage points.
