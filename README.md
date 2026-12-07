# FinRAG: Evidence-Grounded Financial Intelligence from SEC Filings

FinRAG answers investor questions about public companies using their SEC 10-K
filings. It retrieves the most relevant passages from the filing and has a
large language model turn them into structured, cited analysis: key findings
or risks, financial impact, an investor takeaway, and the 10-K sections that
support each claim.

```
SEC EDGAR → 10-K → cleaning → Item section detection → chunking → embeddings
→ semantic retrieval → LLM analysis → investor answer + cited SEC evidence
```

## Features

- **Five companies:** Apple, Microsoft, Alphabet, Amazon and NVIDIA. Add more in `src/companies.py`.
- **Section detection that works across filing styles:** every chunk is labeled with its 10-K Item (for example "Item 1A: Risk Factors").
- **Single-company Q&A:** answers in a fixed investor format with inline `[Source N]` citations.
- **Cross-company comparison:** evidence is retrieved separately from each company's filing, then combined into a side-by-side comparison table.
- **Multi-model comparison:** the same question and the same evidence go to Gemini, Claude and/or OpenAI.
- **Citation checking:** flags citations to sources that don't exist, sources listed but never cited, and listed sections or companies that don't match the real source.
- **Evaluation:** Recall@K, Precision@K and MRR for retrieval; latency, tokens, citation accuracy and LLM-judge groundedness for RAG vs no-RAG answers.
- **Streamlit interface.**

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```
GEMINI_API_KEY=...
# Optional: enable more models for comparison
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
# Optional: override default model names
GEMINI_MODEL=gemini-3.5-flash-lite
CLAUDE_MODEL=claude-sonnet-5-5
OPENAI_MODEL=gpt-5-mini
# Optional: the contact the SEC asks automated clients to identify
SEC_USER_AGENT=FinRAG project your-email@example.com
```

## Usage

Run these commands from the project folder.

**Download filings**

```bash
.venv/bin/python src/sec_loader.py all          # or: AAPL MSFT
```

**Check section detection**

```bash
.venv/bin/python src/text_processor.py
```

**Ask a question**

```bash
.venv/bin/python src/rag_pipeline.py --ticker MSFT "What are Microsoft's main AI risks?"
```

**Compare companies**

```bash
.venv/bin/python src/rag_pipeline.py --compare AAPL MSFT "How do their AI-related risks differ?"
```

**Compare models on identical evidence**

```bash
.venv/bin/python src/rag_pipeline.py --ticker NVDA --models gemini claude "What are NVIDIA's export-control risks?"
```

**Run the web interface**

```bash
.venv/bin/streamlit run src/app.py
```

The first question about a company embeds its filing (about 10–20 seconds).
The embeddings are cached in `data/cache/`, so later runs are fast.

## Evaluation

`evaluation/benchmark.json` holds 27 investor questions across the five
companies. Each question lists the 10-K Items where its answer is expected
(`relevant_items`).

```bash
.venv/bin/python src/evaluate.py                              # retrieval only, no API calls
.venv/bin/python src/evaluate.py --k 1 3 5 10
.venv/bin/python src/evaluate.py --generation                 # RAG vs no-RAG with LLM judge
.venv/bin/python src/evaluate.py --generation --providers gemini claude --judge claude
```

| Metric | Meaning |
|---|---|
| Recall@K (hit rate) | Did any of the top K chunks come from a relevant Item? |
| Precision@K | Share of the top K chunks that come from a relevant Item |
| MRR | 1 / rank of the first relevant chunk |
| Citation accuracy | Share of citations that point to real sources with correct sections (RAG answers only) |
| Groundedness / relevance | 1–5 scores from an LLM judge, checked against the retrieved 10-K evidence |
| Correctness | 1–5, scored only for questions where you fill in `reference_answer` |
| Latency, tokens | Per answer, as reported by each provider |

Results are written to `evaluation/results/` as CSV files plus a JSON summary.

**Limitations to note in the write-up**

- Retrieval relevance is judged at the section level, not the chunk level.
- An LLM judge can be biased, especially when it grades its own model's answers. Use a different provider as judge when you can (`--judge`).
- Correctness needs human-written reference answers.

## Project layout

```
src/
  companies.py       supported companies, filing lookup
  sec_loader.py      download latest 10-K from SEC EDGAR
  text_processor.py  cleaning, Item section detection, chunking
  retriever.py       embeddings (cached), semantic search
  prompts.py         answer / comparison / no-RAG prompts
  llm_providers.py   Gemini, Claude, OpenAI behind one interface
  rag_pipeline.py    ask(), compare(), compare_models(), citation check, CLI
  evaluate.py        retrieval and generation evaluation
  app.py             Streamlit UI
evaluation/
  benchmark.json     benchmark questions with relevant Items
data/                downloaded 10-K text files (+ cache/)
```

## Possible extensions

- Form 8-K and Form 4 filings for more timely event and insider-trading information.
- Chunk-level relevance labels and human reference answers for a stricter evaluation.
- Re-ranking, or filtering retrieval by section (for example, risk questions → Item 1A).
