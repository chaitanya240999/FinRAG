"""
FinRAG pipeline: retrieve SEC 10-K evidence and generate investor answers.

Examples:
    python rag_pipeline.py --ticker MSFT
    python rag_pipeline.py --ticker AAPL "What drives Services growth?"
    python rag_pipeline.py --compare AAPL MSFT "How do their AI-related risks differ?"
    python rag_pipeline.py --ticker NVDA --models gemini claude "What are the export-control risks?"
"""

import argparse
import re
from dataclasses import dataclass, field

from companies import COMPANIES, available_tickers, company_name
from llm_providers import (
    PROVIDERS,
    LLMResponse,
    available_providers,
    default_model,
    generate,
)
from prompts import comparison_prompt, no_rag_prompt, single_company_prompt
from retriever import load_index


DEFAULT_TOP_K = 5


@dataclass
class RAGAnswer:
    question: str
    tickers: list
    sources: list
    response: LLMResponse
    citation_check: dict = field(default_factory=dict)

    @property
    def text(self):
        return self.response.text


def check_citations(answer_text, sources):
    """
    Check that the answer's citations are valid:
      - every [Source N] refers to a source that was actually provided
      - every section named in Supporting Evidence matches that source's
        real SEC section
    """

    # Split the analysis from the Supporting Evidence list
    parts = re.split(r"supporting evidence", answer_text, maxsplit=1, flags=re.IGNORECASE)
    body = parts[0]
    evidence_list = parts[1] if len(parts) > 1 else ""

    def source_numbers(text):
        # Matches "Source 3" and grouped forms like "Sources 1, 2 and 4"
        numbers = set()
        for group in re.findall(r"Sources?\s+(\d+(?:\s*(?:,|and|&)\s*\d+)*)", text):
            numbers.update(int(n) for n in re.findall(r"\d+", group))
        return numbers

    cited = sorted(source_numbers(body))
    valid_numbers = set(range(1, len(sources) + 1))
    invalid = [n for n in cited if n not in valid_numbers]

    # "- Source 2 — Item 1A: Risk Factors" or
    # "- Source 7 — Microsoft — Item 1A: Risk Factors" (dash variants allowed)
    listed = re.findall(
        r"Source\s+(\d+)\s*[—–-]+\s*(?:([^—–\n]*?)\s*[—–-]+\s*)?(Item\s+\w+)",
        evidence_list,
    )
    listed_numbers = sorted({int(number) for number, _, _ in listed})
    listed_not_cited = [n for n in listed_numbers if n not in cited]

    section_mismatches = []
    for number, company, item in listed:
        number = int(number)
        if number not in valid_numbers:
            continue
        source = sources[number - 1]
        wrong_section = not source["section"].lower().startswith(
            item.lower().rstrip(":") + ":"
        )
        wrong_company = bool(company.strip()) and company.strip().lower() not in (
            source["company"].lower(), source["ticker"].lower()
        )
        if wrong_section or wrong_company:
            section_mismatches.append({
                "source": number,
                "listed": f"{company.strip() + ' — ' if company.strip() else ''}{item}",
                "actual": f"{source['company']} — {source['section']}",
            })

    checked = len(cited) + len(listed_numbers)
    errors = len(invalid) + len(listed_not_cited) + len(section_mismatches)

    return {
        "cited_sources": cited,
        "listed_sources": listed_numbers,
        "invalid_citations": invalid,
        "listed_not_cited": listed_not_cited,
        "section_mismatches": section_mismatches,
        "citation_accuracy": 1.0 if not checked else max(0.0, 1 - errors / checked),
    }


def ask(question, ticker="AAPL", provider="gemini", model=None, top_k=DEFAULT_TOP_K):
    """Answer a question about one company's 10-K."""

    index = load_index(ticker, verbose=False)
    sources = index.search(question, top_k=top_k)

    response = generate(
        single_company_prompt(question, sources),
        provider=provider,
        model=model,
    )

    return RAGAnswer(
        question=question,
        tickers=[index.ticker],
        sources=sources,
        response=response,
        citation_check=check_citations(response.text, sources),
    )


def compare(question, tickers, provider="gemini", model=None, top_k=DEFAULT_TOP_K):
    """
    Answer a comparison question across companies. Evidence is retrieved
    separately from each company's filing so every company is represented.
    """

    results_by_company = []
    all_sources = []

    for ticker in tickers:
        index = load_index(ticker, verbose=False)
        results = index.search(question, top_k=top_k)
        results_by_company.append((index.company, results))
        all_sources.extend(results)

    response = generate(
        comparison_prompt(question, results_by_company),
        provider=provider,
        model=model,
    )

    return RAGAnswer(
        question=question,
        tickers=[t.upper() for t in tickers],
        sources=all_sources,
        response=response,
        citation_check=check_citations(response.text, all_sources),
    )


def compare_models(question, ticker="AAPL", providers=None, top_k=DEFAULT_TOP_K):
    """
    Send the same question and the SAME retrieved evidence to several models.
    Returns {provider: RAGAnswer}; failures are returned as error strings.
    """

    providers = providers or available_providers()
    index = load_index(ticker, verbose=False)
    sources = index.search(question, top_k=top_k)
    prompt = single_company_prompt(question, sources)

    answers = {}
    for provider in providers:
        try:
            response = generate(prompt, provider=provider)
            answers[provider] = RAGAnswer(
                question=question,
                tickers=[index.ticker],
                sources=sources,
                response=response,
                citation_check=check_citations(response.text, sources),
            )
        except Exception as error:  # keep going if one provider fails
            answers[provider] = f"{type(error).__name__}: {error}"

    return answers


def ask_without_rag(question, ticker="AAPL", provider="gemini", model=None):
    """Baseline: same model, no retrieved evidence (used in evaluation)."""
    return generate(
        no_rag_prompt(question, company_name(ticker)),
        provider=provider,
        model=model,
    )


def _print_answer(answer, title="FINRAG ANSWER"):
    response = answer.response
    print(f"\n--- {title} ({response.provider}: {response.model}, "
          f"{response.latency_seconds:.1f}s) ---\n")
    print(answer.text)

    check = answer.citation_check
    print(
        f"\n[Citation check] cited: {check['cited_sources']} | "
        f"invalid: {check['invalid_citations'] or 'none'} | "
        f"listed but not cited: {check['listed_not_cited'] or 'none'} | "
        f"section mismatches: {len(check['section_mismatches'])} | "
        f"accuracy: {check['citation_accuracy']:.0%}"
    )

    print("\n[Retrieved sources]")
    for number, source in enumerate(answer.sources, start=1):
        print(f"  Source {number}: {source['ticker']} — {source['section']} "
              f"(similarity {source['score']:.3f})")


def main():
    parser = argparse.ArgumentParser(description="Ask questions about SEC 10-K filings.")
    parser.add_argument("--ticker", choices=list(COMPANIES), help="company to ask about")
    parser.add_argument("--compare", nargs="+", metavar="TICKER",
                        help="compare two or more companies")
    parser.add_argument("--provider", default="gemini", choices=list(PROVIDERS))
    parser.add_argument("--models", nargs="+", metavar="PROVIDER",
                        help=f"compare several models on the same evidence "
                             f"({', '.join(PROVIDERS)})")
    parser.add_argument("-q", "--question", dest="question_flag",
                        help="the question (alternative to the positional argument)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("question", nargs="?")
    args = parser.parse_args()
    args.question = args.question_flag or args.question

    if args.models:
        # "--models gemini claude question..." : split providers from question
        extra = [m for m in args.models if m.lower() not in PROVIDERS]
        args.models = [m.lower() for m in args.models if m.lower() in PROVIDERS]
        if extra and not args.question:
            args.question = " ".join(extra)

    downloaded = available_tickers()

    if args.compare:
        # "--compare AAPL MSFT question..." : argparse puts the question in
        # args.compare too, so split tickers from the question text.
        tickers = [t.upper() for t in args.compare if t.upper() in COMPANIES]
        extra = [t for t in args.compare if t.upper() not in COMPANIES]
        if extra and not args.question:
            args.question = " ".join(extra)
        if len(tickers) < 2:
            print("Choose at least two companies to compare, e.g. --compare AAPL MSFT")
            return
    else:
        ticker = args.ticker
        if not ticker:
            ticker = input(
                f"Choose a company ({', '.join(downloaded)}): "
            ).strip().upper() or "AAPL"
        tickers = [ticker]

    missing = [t for t in tickers if t not in downloaded]
    if missing:
        print(f"No downloaded 10-K for {', '.join(missing)}. "
              f"Run: python src/sec_loader.py {' '.join(missing)}")
        return

    question = args.question
    if not question:
        names = " and ".join(company_name(t) for t in tickers)
        question = input(f"Enter your question about {names}: ").strip()
    if not question:
        print("Please enter a question.")
        return

    print("Loading filings and retrieving evidence...")
    for ticker in tickers:
        load_index(ticker)

    if args.compare:
        _print_answer(
            compare(question, tickers, provider=args.provider, top_k=args.top_k),
            title="FINRAG COMPARISON",
        )

    elif args.models:
        answers = compare_models(question, tickers[0], args.models, top_k=args.top_k)
        for provider, answer in answers.items():
            if isinstance(answer, str):
                print(f"\n--- {provider}: failed — {answer}")
            else:
                _print_answer(answer, title=f"{PROVIDERS[provider]['label'].upper()}")

    else:
        _print_answer(ask(question, tickers[0], provider=args.provider, top_k=args.top_k))


if __name__ == "__main__":
    main()
