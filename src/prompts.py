"""Prompt templates for FinRAG."""


def build_context(results, source_offset=0):
    """Combine retrieved SEC chunks into numbered sources for the LLM."""

    context_parts = []

    for number, result in enumerate(results, start=1 + source_offset):
        context_parts.append(
            f"Source {number}\n"
            f"Company: {result['company']} ({result['ticker']}), "
            f"10-K filed {result['filing_date']}\n"
            f"SEC Section: {result['section']}\n"
            f"Evidence:\n{result['text']}"
        )

    return "\n\n".join(context_parts)


SHARED_RULES = """Rules:
- Use only the SEC filing evidence provided below. Do not use outside information.
- Do not invent numbers or financial impacts that the evidence does not support.
- Do not provide buy, sell, or hold recommendations.
- If the evidence is insufficient to answer, say so clearly.
- Cite sources inline as [Source N] wherever you make a claim.
- Every source listed under Supporting Evidence must be cited at least once
  in the analysis above it, and its SEC section must be copied exactly as given."""


def single_company_prompt(question, results):
    company = results[0]["company"] if results else "the company"

    return f"""You are a financial research assistant analyzing {company}'s SEC 10-K filing.

Answer the investor's question using only the SEC filing evidence provided below.

Structure your answer with these four sections:

1. Key Findings
   Directly answer the question using the most relevant evidence.
   If the question is specifically about risks, title this section
   "Key Risks" instead.

2. Financial Impact
   Explain the effect on revenue, growth, costs, margins, profitability,
   operations, or financial condition where the evidence supports it.
   Label forward-looking or uncertain effects as potential impacts.

3. Investor Takeaway
   The most important points an investor should understand from the
   evidence, in two to four sentences.

4. Supporting Evidence
   List only the sources you cited, one per line, in the form:
   - Source 1 — Item 1A: Risk Factors

{SHARED_RULES}

Question:
{question}

SEC Filing Evidence:
{build_context(results)}
"""


def comparison_prompt(question, results_by_company):
    """
    results_by_company: list of (company_name, results) pairs. Sources are
    numbered continuously across companies so citations stay unambiguous.
    """

    context_blocks = []
    offset = 0
    names = []

    for company, results in results_by_company:
        names.append(company)
        context_blocks.append(
            f"===== {company} =====\n{build_context(results, source_offset=offset)}"
        )
        offset += len(results)

    company_list = " and ".join(names) if len(names) == 2 else ", ".join(names)

    return f"""You are a financial research assistant comparing the SEC 10-K filings of {company_list}.

Answer the investor's question by comparing the companies using only the
SEC filing evidence provided below. Evidence for each company comes only
from that company's own filing.

Structure your answer with these sections:

1. Comparison Summary
   Two to four sentences on the most important similarities and differences.

2. Company-by-Company Findings
   A short subsection for each company with its key points.

3. Side-by-Side Comparison
   A markdown table with one row per comparison dimension relevant to the
   question (for example: exposure, magnitude, mitigation, financial impact)
   and one column per company. Write "Not disclosed in retrieved evidence"
   where a company's evidence does not cover a dimension.

4. Investor Takeaway
   What an investor should understand from the differences.

5. Supporting Evidence
   List only the sources you cited, one per line, in the form:
   - Source 3 — Microsoft — Item 1A: Risk Factors

{SHARED_RULES}
- Never attribute evidence from one company's filing to another company.

Question:
{question}

SEC Filing Evidence:
{chr(10).join(context_blocks)}
"""


def no_rag_prompt(question, company):
    """Baseline for the evaluation: the same model with no retrieved evidence."""

    return f"""You are a financial research assistant. Answer the investor's question
about {company} based on what you know about its most recent annual report
(Form 10-K).

Structure your answer with: Key Findings, Financial Impact, Investor Takeaway.
Do not provide buy, sell, or hold recommendations. If you are unsure, say so.

Question:
{question}
"""
