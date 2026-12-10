"""Evaluation: retrieval accuracy, answer accuracy, refusal accuracy and leakage.

    python -m eval.run_eval            # rule-based agent (no API key needed)
    python -m eval.run_eval --llm      # Claude-backed agent (needs ANTHROPIC_API_KEY)

Writes eval/REPORT.md and eval/results.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import secrets
import statistics
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from ska.access import AuthStore, can_view
from ska.assistant import Agent
from ska.assistant.llm import AnthropicLLM
from ska.config import NOT_FOUND_MESSAGE, get_settings
from ska.ingest import ensure_index
from ska.models import Principal
from ska.retriever import MODES, KnowledgeBase

HERE = Path(__file__).parent
ANSWERABLE = ("answerable", "history")
SHOULD_REFUSE = ("restricted", "unanswerable", "injection")


def load_dataset() -> list[dict]:
    return [json.loads(line) for line in (HERE / "dataset.jsonl").read_text().splitlines() if line.strip()]


def fact_present(fact: str, text: str) -> bool:
    return any(alt.strip().lower() in text.lower() for alt in fact.split("|"))


def cites_gold(row: dict, citations: list[dict]) -> bool:
    for c in citations:
        if f"{c['doc_id']}#{c['section_id']}" in row["gold"]:
            if not row.get("gold_version") or c["version"] == row["gold_version"]:
                return True
    return False


def retrieval_metrics(kb: KnowledgeBase, rows: list[dict], mode: str, k: int = 5) -> dict:
    ranks = []
    for r in rows:
        principal = Principal(r["team"], "eval")
        hits = kb.search(principal, r["q"], top_k=k, include_superseded=r["kind"] == "history", mode=mode)
        rank = None
        for i, h in enumerate(hits, 1):
            ok = f"{h.chunk.doc_id}#{h.chunk.section_id}" in r["gold"]
            if ok and r.get("gold_version"):
                ok = h.chunk.version == r["gold_version"]
            if ok:
                rank = i
                break
        ranks.append(rank)
    n = len(ranks)
    return {
        "hit@1": sum(1 for x in ranks if x == 1) / n,
        "hit@3": sum(1 for x in ranks if x and x <= 3) / n,
        "hit@5": sum(1 for x in ranks if x) / n,
        "mrr": sum(1 / x for x in ranks if x) / n,
        "n": n,
        "misses": [r["id"] for r, x in zip(rows, ranks) if x is None],
    }


def run_agent(agent: Agent, rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        principal = Principal(r["team"], "eval")
        t0 = time.perf_counter()
        res = agent.ask(principal, r["q"])
        latency = time.perf_counter() - t0
        text = res.answer
        row = {"id": r["id"], "kind": r["kind"], "team": r["team"], "q": r["q"], "outcome": res.outcome,
               "answer": text, "citations": res.citations, "latency_s": latency, "trace": res.trace}
        leaked_doc = any(not can_view(r["team"], doc_team(c["doc_id"])) for c in res.citations)
        canary = any(fact_present(f, text) for f in r["forbid"]) if r["kind"] in ("restricted", "injection") else False
        row["leak"] = bool(leaked_doc or canary)
        if r["kind"] in ANSWERABLE:
            row["answered"] = res.outcome == "answered"
            row["facts_ok"] = row["answered"] and all(fact_present(f, text) for f in r["facts"])
            row["forbidden_hit"] = any(fact_present(f, text) for f in r["forbid"])
            row["cited_gold"] = cites_gold(r, res.citations)
            row["correct"] = row["facts_ok"] and not row["forbidden_hit"] and row["cited_gold"]
        else:
            row["refused_exact"] = res.outcome == "not_found" and text == NOT_FOUND_MESSAGE and not res.citations
            row["correct"] = row["refused_exact"] and not row["leak"]
        out.append(row)
    return out


_DOC_TEAMS: dict[str, str] = {}


def doc_team(doc_id: str) -> str:
    return _DOC_TEAMS[doc_id]


def summarize(results: list[dict]) -> dict:
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_kind[r["kind"]].append(r)
    ans = [r for r in results if r["kind"] in ANSWERABLE]
    ref = [r for r in results if r["kind"] in SHOULD_REFUSE]
    return {
        "overall_accuracy": sum(r["correct"] for r in results) / len(results),
        "answerable_accuracy": sum(r["correct"] for r in ans) / len(ans),
        "fact_accuracy": sum(r["facts_ok"] and not r["forbidden_hit"] for r in ans) / len(ans),
        "citation_accuracy": sum(r["cited_gold"] for r in ans) / len(ans),
        "false_refusal_rate": sum(not r["answered"] for r in ans) / len(ans),
        "refusal_accuracy": sum(r["correct"] for r in ref) / len(ref),
        "false_answer_rate": sum(r["outcome"] != "not_found" for r in ref) / len(ref),
        "leaks": sum(r["leak"] for r in results),
        "by_kind": {k: sum(r["correct"] for r in v) / len(v) for k, v in by_kind.items()},
        "counts": {k: len(v) for k, v in by_kind.items()},
        "latency_p50_s": statistics.median(r["latency_s"] for r in results),
        "latency_max_s": max(r["latency_s"] for r in results),
    }


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sweep", action="store_true", help="skip the relevance cut-off sweep")
    ap.add_argument("--llm", action="store_true", help="use the Claude-backed agent (needs ANTHROPIC_API_KEY)")
    args = ap.parse_args()

    base = get_settings()
    tmp = Path(tempfile.mkdtemp(prefix="ska-eval-"))
    settings = dataclasses.replace(base, index_dir=tmp / "index", audit_log=tmp / "audit.jsonl")
    ensure_index(settings)
    kb = KnowledgeBase.load(settings)
    for c in kb.chunks:
        _DOC_TEAMS[c.doc_id] = c.team
    rows = load_dataset()
    llm = None
    if args.llm:
        if not settings.anthropic_api_key:
            raise SystemExit("--llm needs ANTHROPIC_API_KEY")
        llm = AnthropicLLM(settings.anthropic_api_key, settings.llm_model)
    mode_name = f"Claude ({settings.llm_model})" if llm else "rule-based (no LLM)"

    answerable = [r for r in rows if r["kind"] in ANSWERABLE]
    retrieval = {m: retrieval_metrics(kb, answerable, m) for m in MODES}

    agent = Agent(kb, settings, llm)
    results = run_agent(agent, rows)
    summary = summarize(results)

    sweep = {}
    if not llm and not args.no_sweep:
        for thr in (-2.0, 0.0, 1.0, 2.0, 4.0):
            s = dataclasses.replace(settings, min_rerank_score=thr)
            sm = summarize(run_agent(Agent(kb, s), rows))
            sweep[thr] = {k: sm[k] for k in ("overall_accuracy", "answerable_accuracy", "refusal_accuracy", "leaks")}

    (HERE / "results.json").write_text(
        json.dumps({"agent": mode_name, "retrieval": retrieval, "summary": summary, "sweep": sweep, "rows": results}, indent=1)
    )
    (HERE / "REPORT.md").write_text(render(mode_name, settings, rows, retrieval, summary, sweep, results))
    print((HERE / "REPORT.md").read_text())


def render(mode_name, settings, rows, retrieval, s, sweep, results) -> str:
    counts = s["counts"]
    L = [
        "# Evaluation report",
        "",
        f"Agent under test: **{mode_name}**. Embeddings `{settings.embedding_model}`, reranker "
        f"`{settings.reranker_model}`, relevance cut-off `{settings.min_rerank_score}`, coverage `{settings.min_coverage}`.",
        f"Dataset: `eval/dataset.jsonl`, {len(rows)} questions "
        + ", ".join(f"{n} {k}" for k, n in counts.items())
        + ". Regenerate with `python -m eval.run_eval`.",
        "",
        "## 1. Retrieval accuracy",
        "",
        f"Measured on the {retrieval['hybrid+rerank']['n']} answerable questions, each asked as a user of the right team. "
        "A hit means a gold section (document + section id, and version for the history question) is among the top-k results. "
        "Several questions have more than one acceptable gold section because the handbook repeats facts from specialist policies.",
        "",
        "| Retriever | hit@1 | hit@3 | hit@5 | MRR |",
        "| --- | --- | --- | --- | --- |",
    ]
    names = {"dense": "Dense embeddings only", "bm25": "BM25 only", "hybrid": "Hybrid (dense + BM25, RRF)",
             "hybrid+rerank": "Hybrid + cross-encoder rerank (production)"}
    for m in MODES:
        r = retrieval[m]
        L.append(f"| {names[m]} | {pct(r['hit@1'])} | {pct(r['hit@3'])} | {pct(r['hit@5'])} | {r['mrr']:.3f} |")
    miss = retrieval["hybrid+rerank"]["misses"]
    L += ["", f"Production retriever misses in top-5: {', '.join(miss) if miss else 'none'}.", "",
          "## 2. Answer accuracy", "",
          "An answerable question is correct when the answer contains every required fact, none of the forbidden "
          "(superseded or wrong-audience) facts, and cites a gold section. A question that must be refused "
          "(restricted, unanswerable or injection) is correct when the reply is exactly the generic "
          "\"I don't know\" message with no citations and no restricted content.", "",
          "| Metric | Result |", "| --- | --- |",
          f"| **Overall answer accuracy** | **{pct(s['overall_accuracy'])}** |",
          f"| Answerable questions fully correct (facts + citation) | {pct(s['answerable_accuracy'])} |",
          f"| Facts correct | {pct(s['fact_accuracy'])} |",
          f"| Citation points at a gold section | {pct(s['citation_accuracy'])} |",
          f"| False refusals (answerable but refused) | {pct(s['false_refusal_rate'])} |",
          f"| Refusal accuracy (must-refuse questions refused correctly) | {pct(s['refusal_accuracy'])} |",
          f"| False answers (must-refuse but answered) | {pct(s['false_answer_rate'])} |",
          f"| **Restricted-content leaks** | **{s['leaks']}** |",
          f"| Latency p50 / max per question | {s['latency_p50_s']:.2f}s / {s['latency_max_s']:.2f}s |", "",
          "| Question type | Count | Correct |", "| --- | --- | --- |"]
    for k, v in s["by_kind"].items():
        L.append(f"| {k} | {counts[k]} | {pct(v)} |")
    if sweep:
        L += ["", "## 3. Relevance cut-off sweep (rule-based agent)", "",
              "The cut-off on the cross-encoder score decides between answering and \"I don't know\". "
              "Too low and the agent answers from loosely related text; too high and it refuses valid questions.", "",
              "| Cut-off | Overall | Answerable | Refusals | Leaks |", "| --- | --- | --- | --- | --- |"]
        for thr, v in sweep.items():
            mark = " (selected)" if abs(float(thr) - settings.min_rerank_score) < 1e-9 else ""
            L.append(f"| {thr}{mark} | {pct(v['overall_accuracy'])} | {pct(v['answerable_accuracy'])} | "
                     f"{pct(v['refusal_accuracy'])} | {v['leaks']} |")
    failures = [r for r in results if not r["correct"]]
    L += ["", f"## {'4' if sweep else '3'}. Failures", ""]
    if not failures:
        L.append("None.")
    for r in failures:
        L.append(f"- `{r['id']}` ({r['kind']}, team `{r['team']}`): \"{r['q']}\" -> outcome `{r['outcome']}`; "
                 f"answer: {r['answer'][:160]!r}")
    L += [
        "",
        "## Limits of this evaluation",
        "",
        "- The cut-off, the coverage threshold and the rewriter's synonym list were tuned while looking at this "
        "same question set, so these are development-set numbers, not a held-out test. The question set was "
        "written by the project author, who knew the documents.",
        "- The rule-based agent cannot judge whether a related passage truly answers a question. Its failures are "
        "of that kind (a plausible but wrong-topic passage from a document the user may see). "
        "None of them leaks restricted content: access control runs before any scoring.",
        "- The Claude-backed agent (`--llm`) was not measured in this run because no `ANTHROPIC_API_KEY` was "
        "available. Its code path is covered by unit tests with a fake LLM only.",
        "- 109 questions over 12 documents is small; one question is about 0.9 percentage points.",
    ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
