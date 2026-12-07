"""
FinRAG evaluation.

1. Retrieval (no API calls):
     Hit Rate / Recall@K  - did any of the top K chunks come from a relevant Item?
     Precision@K          - share of the top K chunks from a relevant Item
     MRR                  - 1 / rank of the first relevant chunk

2. Generation (calls the LLM):
     RAG vs no-RAG with the same model and the same question:
       latency, tokens, citation accuracy (RAG only), and LLM-judge scores
       for groundedness, relevance, and (if reference_answer is filled in)
       correctness. Groundedness for BOTH answers is judged against the same
       retrieved SEC evidence, so it measures how well each answer is
       supported by the filing.

Usage:
    python evaluate.py                      # retrieval metrics only
    python evaluate.py --k 3 5 10           # several K values
    python evaluate.py --generation         # + RAG vs no-RAG with Gemini
    python evaluate.py --generation --providers gemini claude --limit 5
    python evaluate.py --generation --judge claude

Results are written to evaluation/results/.
"""

import argparse
import csv
import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

from companies import available_tickers
from llm_providers import available_providers, generate
from retriever import load_index


ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_PATH = ROOT / "evaluation" / "benchmark.json"
RESULTS_DIR = ROOT / "evaluation" / "results"


def load_benchmark(path=BENCHMARK_PATH, tickers=None):
    questions = json.loads(Path(path).read_text())["questions"]
    downloaded = set(available_tickers())
    questions = [q for q in questions if q["ticker"] in downloaded]
    if tickers:
        questions = [q for q in questions if q["ticker"] in tickers]
    return questions


# ---------------------------------------------------------------- retrieval

def retrieval_metrics(question, results, k):
    relevant = set(question["relevant_items"])
    flags = [result["item"] in relevant for result in results[:k]]
    first_hit = next((rank for rank, hit in enumerate(flags, start=1) if hit), None)

    return {
        "hit": 1.0 if first_hit else 0.0,
        "precision": sum(flags) / k,
        "reciprocal_rank": 1 / first_hit if first_hit else 0.0,
    }


def evaluate_retrieval(questions, k_values):
    max_k = max(k_values)
    rows = []

    for question in questions:
        index = load_index(question["ticker"], verbose=False)
        results = index.search(question["question"], top_k=max_k)

        row = {
            "id": question["id"],
            "ticker": question["ticker"],
            "category": question["category"],
            "relevant_items": "|".join(question["relevant_items"]),
            "retrieved_items": "|".join(str(r["item"]) for r in results),
        }
        for k in k_values:
            metrics = retrieval_metrics(question, results, k)
            row[f"recall@{k}"] = metrics["hit"]
            row[f"precision@{k}"] = metrics["precision"]
            row[f"mrr@{k}"] = metrics["reciprocal_rank"]
        rows.append(row)

    return rows


def summarize(rows, columns, group_by=None):
    """Mean of each column, overall and optionally per group."""

    def means(subset):
        return {c: statistics.mean(r[c] for r in subset if r.get(c) is not None)
                for c in columns if any(r.get(c) is not None for r in subset)}

    summary = {"overall": {"n": len(rows), **means(rows)}}
    if group_by:
        for value in sorted({r[group_by] for r in rows}):
            subset = [r for r in rows if r[group_by] == value]
            summary[value] = {"n": len(subset), **means(subset)}
    return summary


def print_summary(title, summary, columns):
    name_width = max(10, max(len(name) for name in summary) + 2)
    widths = [max(10, len(c) + 2) for c in columns]

    print(f"\n{title}")
    header = f"{'':<{name_width}}{'n':>4}" + "".join(
        f"{c:>{w}}" for c, w in zip(columns, widths)
    )
    print(header)
    print("-" * len(header))
    for name, values in summary.items():
        cells = "".join(
            f"{values[c]:>{w}.3f}" if isinstance(values.get(c), float) else f"{'-':>{w}}"
            for c, w in zip(columns, widths)
        )
        print(f"{name:<{name_width}}{values['n']:>4}{cells}")


# --------------------------------------------------------------- generation

JUDGE_PROMPT = """You are grading an answer to an investor's question about {company}'s 10-K filing.

SEC filing evidence (the ground truth for this grading):
{evidence}

{reference_block}Question: {question}

Answer to grade:
{answer}

Score the answer from 1 (worst) to 5 (best) on:
- groundedness: are the answer's factual claims supported by the SEC evidence above?
  Claims not found in the evidence lower the score, even if they might be true.
- relevance: does the answer directly address the question?
{correctness_line}
Reply with only a JSON object, for example:
{{"groundedness": 4, "relevance": 5{correctness_example}, "explanation": "one sentence"}}
"""


def judge(question, answer_text, sources, judge_provider):
    reference = question.get("reference_answer", "").strip()

    prompt = JUDGE_PROMPT.format(
        company=sources[0]["company"],
        evidence="\n\n".join(
            f"[{s['section']}]\n{s['text']}" for s in sources
        ),
        reference_block=f"Reference answer written by a human:\n{reference}\n\n" if reference else "",
        question=question["question"],
        answer=answer_text,
        correctness_line=(
            "- correctness: does the answer agree with the reference answer?\n"
            if reference else ""
        ),
        correctness_example=', "correctness": 4' if reference else "",
    )

    response = with_retry(generate, prompt, provider=judge_provider)
    match = re.search(r"\{.*\}", response.text, flags=re.DOTALL)

    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}


def with_retry(function, *args, attempts=4, **kwargs):
    """Retry on rate limits / transient API errors with backoff."""
    for attempt in range(attempts):
        try:
            return function(*args, **kwargs)
        except Exception as error:
            if attempt == attempts - 1:
                raise
            wait = 5 * 2 ** attempt
            print(f"    {type(error).__name__}: retrying in {wait}s")
            time.sleep(wait)


def evaluate_generation(questions, providers, judge_provider, top_k):
    # Imported here so retrieval-only runs don't need API keys
    from prompts import no_rag_prompt, single_company_prompt
    from rag_pipeline import check_citations

    rows = []

    for number, question in enumerate(questions, start=1):
        index = load_index(question["ticker"], verbose=False)
        sources = index.search(question["question"], top_k=top_k)
        print(f"[{number}/{len(questions)}] {question['id']}: {question['question']}")

        for provider in providers:
            for mode in ("rag", "no_rag"):
                prompt = (
                    single_company_prompt(question["question"], sources)
                    if mode == "rag"
                    else no_rag_prompt(question["question"], index.company)
                )
                try:
                    response = with_retry(generate, prompt, provider=provider)
                except Exception as error:
                    print(f"    {provider}/{mode} failed: {error}")
                    continue

                row = {
                    "id": question["id"],
                    "ticker": question["ticker"],
                    "category": question["category"],
                    "provider": provider,
                    "model": response.model,
                    "mode": mode,
                    "latency_s": round(response.latency_seconds, 2),
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "citation_accuracy": (
                        check_citations(response.text, sources)["citation_accuracy"]
                        if mode == "rag" else None
                    ),
                }

                if judge_provider:
                    scores = judge(question, response.text, sources, judge_provider)
                    for name in ("groundedness", "relevance", "correctness"):
                        value = scores.get(name)
                        row[name] = float(value) if isinstance(value, (int, float)) else None
                    row["judge_explanation"] = scores.get("explanation", "")

                row["answer"] = response.text
                rows.append(row)

    return rows


# ---------------------------------------------------------------------- main

def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate FinRAG.")
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--tickers", nargs="+", help="limit to these companies")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--generation", action="store_true",
                        help="also run RAG vs no-RAG answer generation")
    parser.add_argument("--providers", nargs="+", default=None,
                        help="LLM providers for generation (default: all with API keys)")
    parser.add_argument("--judge", default="gemini",
                        help="provider used as LLM judge, or 'none'")
    parser.add_argument("--top-k", type=int, default=5, help="chunks given to the LLM")
    args = parser.parse_args()

    questions = load_benchmark(tickers=[t.upper() for t in args.tickers or []])
    if args.limit:
        questions = questions[:args.limit]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    k_values = sorted(set(args.k))

    print(f"Evaluating retrieval on {len(questions)} questions...")
    retrieval_rows = evaluate_retrieval(questions, k_values)
    columns = [f"{m}@{k}" for k in k_values for m in ("recall", "precision", "mrr")]
    retrieval_summary = summarize(retrieval_rows, columns, group_by="ticker")
    print_summary("RETRIEVAL (section-level relevance)", retrieval_summary, columns)

    write_csv(retrieval_rows, RESULTS_DIR / f"retrieval_{stamp}.csv")
    summary = {"retrieval": retrieval_summary}

    if args.generation:
        providers = args.providers or available_providers()
        judge_provider = None if args.judge == "none" else args.judge
        print(f"\nGenerating answers with {', '.join(providers)} "
              f"(judge: {judge_provider or 'none'})...")

        generation_rows = evaluate_generation(questions, providers, judge_provider, args.top_k)

        metric_columns = ["latency_s", "output_tokens", "citation_accuracy",
                          "groundedness", "relevance", "correctness"]
        for row in generation_rows:
            row["system"] = f"{row['provider']}/{row['mode']}"
        generation_summary = summarize(generation_rows, metric_columns, group_by="system")
        generation_summary.pop("overall")
        print_summary("GENERATION (mean per model and mode)", generation_summary, metric_columns)

        write_csv(generation_rows, RESULTS_DIR / f"generation_{stamp}.csv")
        summary["generation"] = generation_summary

    summary_path = RESULTS_DIR / f"summary_{stamp}.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nResults saved in {RESULTS_DIR} (timestamp {stamp})")


if __name__ == "__main__":
    main()
