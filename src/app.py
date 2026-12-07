"""
FinRAG web interface.

Run from the project folder:
    .venv/bin/streamlit run src/app.py
"""

import warnings

warnings.filterwarnings("ignore")

import streamlit as st  # noqa: E402

from companies import COMPANIES, available_tickers, company_name  # noqa: E402
from llm_providers import PROVIDERS, available_providers, default_model  # noqa: E402
from rag_pipeline import ask, compare, compare_models  # noqa: E402
from retriever import load_index  # noqa: E402


st.set_page_config(page_title="FinRAG", layout="wide")


@st.cache_resource(show_spinner="Loading filing and embeddings...")
def cached_index(ticker):
    return load_index(ticker, verbose=False)


EXAMPLES = {
    "Ask about one company": [
        "What risks does the company face from its global supply chain?",
        "What drove changes in total revenue this year?",
        "How did gross margin change and why?",
        "What are the main risks related to artificial intelligence?",
    ],
    "Compare companies": [
        "How do these companies differ in their AI-related risks?",
        "How do their capital expenditures and infrastructure investments compare?",
        "How do their regulatory and antitrust exposures differ?",
    ],
    "Compare models": [
        "What are the company's main cybersecurity risks?",
        "What drove growth in the cloud business?",
    ],
}


def label(ticker):
    return f"{company_name(ticker)} ({ticker})"


def show_citation_check(check):
    problems = (
        len(check["invalid_citations"])
        + len(check["listed_not_cited"])
        + len(check["section_mismatches"])
    )
    text = (
        f"Citation check: {check['citation_accuracy']:.0%} accurate · "
        f"cited sources {check['cited_sources'] or 'none'}"
    )
    if problems:
        st.warning(text)
        if check["invalid_citations"]:
            st.caption(f"Cites sources that were not provided: {check['invalid_citations']}")
        if check["listed_not_cited"]:
            st.caption(f"Listed as evidence but never cited: {check['listed_not_cited']}")
        for mismatch in check["section_mismatches"]:
            st.caption(
                f"Source {mismatch['source']} listed as {mismatch['listed']}, "
                f"actually {mismatch['actual']}"
            )
    else:
        st.success(text)


def show_sources(sources):
    st.markdown("#### Retrieved SEC evidence")
    for number, source in enumerate(sources, start=1):
        title = (
            f"Source {number} · {source['company']} · {source['section']} · "
            f"similarity {source['score']:.3f}"
        )
        with st.expander(title):
            st.caption(f"10-K filed {source['filing_date']}")
            st.text(source["text"])


def show_answer(answer):
    response = answer.response
    st.caption(
        f"{PROVIDERS[response.provider]['label']} · {response.model} · "
        f"{response.latency_seconds:.1f}s"
        + (f" · {response.output_tokens} output tokens" if response.output_tokens else "")
    )
    st.markdown(answer.text)
    show_citation_check(answer.citation_check)


# ------------------------------------------------------------------ sidebar

st.sidebar.title("FinRAG")
st.sidebar.caption("Evidence-grounded financial analysis from SEC 10-K filings")

tickers = available_tickers()
providers = available_providers()

if not tickers:
    st.error("No filings downloaded yet. Run: python src/sec_loader.py all")
    st.stop()
if not providers:
    st.error("No LLM API key found. Add GEMINI_API_KEY (or another provider) to .env")
    st.stop()

mode = st.sidebar.radio("Mode", list(EXAMPLES))

if mode == "Compare companies":
    selected = st.sidebar.multiselect(
        "Companies", tickers, default=tickers[:2], format_func=label
    )
else:
    selected = [st.sidebar.selectbox("Company", tickers, format_func=label)]

if mode == "Compare models":
    chosen_providers = st.sidebar.multiselect(
        "Models", providers, default=providers,
        format_func=lambda p: f"{PROVIDERS[p]['label']} ({default_model(p)})",
    )
else:
    provider = st.sidebar.selectbox(
        "Model", providers,
        format_func=lambda p: f"{PROVIDERS[p]['label']} ({default_model(p)})",
    )

top_k = st.sidebar.slider("Evidence chunks per company", 3, 10, 5)

missing = [p for p in PROVIDERS if p not in providers]
if missing:
    st.sidebar.caption(
        "Add API keys to .env to enable: "
        + ", ".join(PROVIDERS[p]["label"] for p in missing)
    )
not_downloaded = [t for t in COMPANIES if t not in tickers]
if not_downloaded:
    st.sidebar.caption(
        "Not downloaded: " + ", ".join(not_downloaded)
        + " (python src/sec_loader.py " + " ".join(not_downloaded) + ")"
    )

for ticker in selected:
    index = cached_index(ticker)
    st.sidebar.caption(f"{label(ticker)}: 10-K filed {index.filing_date}, {len(index.chunks)} chunks")


# --------------------------------------------------------------------- main

names = " vs ".join(company_name(t) for t in selected) or "—"
st.header(f"{mode}: {names}")

example = st.selectbox("Example questions", ["(type your own)"] + EXAMPLES[mode])
question = st.text_area(
    "Investor question",
    value="" if example == "(type your own)" else example,
    height=80,
)

run = st.button("Analyze", type="primary", disabled=not question.strip())

st.caption(
    "Answers are generated only from the retrieved 10-K evidence and are not "
    "investment advice."
)

if run:
    question = question.strip()

    if mode == "Compare companies":
        if len(selected) < 2:
            st.error("Select at least two companies to compare.")
            st.stop()
        with st.spinner("Retrieving evidence from each filing and comparing..."):
            answer = compare(question, selected, provider=provider, top_k=top_k)
        show_answer(answer)
        show_sources(answer.sources)

    elif mode == "Compare models":
        if not chosen_providers:
            st.error("Select at least one model.")
            st.stop()
        with st.spinner("Sending the same evidence to each model..."):
            answers = compare_models(question, selected[0], chosen_providers, top_k=top_k)

        columns = st.columns(len(answers))
        sources = None
        for column, (name, answer) in zip(columns, answers.items()):
            with column:
                st.subheader(PROVIDERS[name]["label"])
                if isinstance(answer, str):
                    st.error(answer)
                else:
                    show_answer(answer)
                    sources = answer.sources
        if sources:
            show_sources(sources)

    else:
        with st.spinner("Retrieving evidence and generating analysis..."):
            answer = ask(question, selected[0], provider=provider, top_k=top_k)
        show_answer(answer)
        show_sources(answer.sources)
