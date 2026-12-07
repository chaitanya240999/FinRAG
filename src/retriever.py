import argparse
import hashlib
from functools import lru_cache

import torch
from sentence_transformers import SentenceTransformer, util

from companies import (
    COMPANIES,
    DATA_DIR,
    company_name,
    filing_date,
    latest_filing_path,
)
from text_processor import clean_text, create_chunks_with_metadata


MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

# Embeddings are saved here so each filing is only embedded once
CACHE_DIR = DATA_DIR / "cache"


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load the sentence-transformer model once per process."""
    return SentenceTransformer(MODEL_NAME)


def load_chunks(ticker="AAPL", filing_path=None):
    """Load a company's 10-K and convert it into clean, labeled chunks."""

    ticker = ticker.upper()
    filing_path = filing_path or latest_filing_path(ticker)

    raw_text = filing_path.read_text(encoding="utf-8")
    cleaned_text = clean_text(raw_text)

    chunks = create_chunks_with_metadata(
        cleaned_text,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
    )

    for chunk in chunks:
        chunk["ticker"] = ticker
        chunk["company"] = company_name(ticker)
        chunk["filing_date"] = filing_date(filing_path)

    return chunks


def _cache_path(chunks, filing_path):
    """
    Cache file name includes a hash of the chunk texts, so any change to
    cleaning/chunking automatically invalidates old embeddings.
    """

    digest = hashlib.sha1(
        (MODEL_NAME + "".join(chunk["text"] for chunk in chunks)).encode("utf-8")
    ).hexdigest()[:12]

    return CACHE_DIR / f"{filing_path.stem}_{digest}.pt"


class CompanyIndex:
    """Chunks and embeddings for one company's 10-K."""

    def __init__(self, ticker, chunks, embeddings, filing_path):
        self.ticker = ticker
        self.company = company_name(ticker)
        self.chunks = chunks
        self.embeddings = embeddings
        self.filing_path = filing_path

    @property
    def filing_date(self):
        return filing_date(self.filing_path)

    def search(self, question, top_k=5):
        return retrieve_chunks(
            question,
            self.chunks,
            get_embedding_model(),
            self.embeddings,
            top_k=top_k,
        )


_INDEXES = {}


def load_index(ticker, verbose=True):
    """Build (or load from cache) the searchable index for a company."""

    ticker = ticker.upper()
    if ticker in _INDEXES:
        return _INDEXES[ticker]

    filing_path = latest_filing_path(ticker)
    chunks = load_chunks(ticker, filing_path)
    cache_path = _cache_path(chunks, filing_path)

    if cache_path.exists():
        embeddings = torch.load(cache_path)
        if verbose:
            print(f"Loaded cached embeddings for {ticker} ({len(chunks)} chunks)")
    else:
        if verbose:
            print(f"Embedding {len(chunks)} chunks for {ticker} (first run only)...")
        embeddings = get_embedding_model().encode(
            [chunk["text"] for chunk in chunks],
            convert_to_tensor=True,
            show_progress_bar=verbose,
        ).cpu()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(embeddings, cache_path)

    index = CompanyIndex(ticker, chunks, embeddings, filing_path)
    _INDEXES[ticker] = index

    return index


def retrieve_chunks(question, chunks, model, chunk_embeddings, top_k=5):
    """Return the chunks most relevant to the user's question."""

    # Convert the user's question into an embedding
    question_embedding = model.encode(question, convert_to_tensor=True).cpu()

    # Compare the question against all filing chunks
    scores = util.cos_sim(question_embedding, chunk_embeddings)[0]

    # Get the indexes of the highest-scoring chunks
    top_results = scores.topk(k=min(top_k, len(chunks)))

    results = []

    for score, index in zip(top_results.values, top_results.indices):
        chunk = chunks[int(index)]
        results.append({**chunk, "score": float(score)})

    return results


def main():
    parser = argparse.ArgumentParser(description="Semantic search over a 10-K.")
    parser.add_argument("--ticker", default="AAPL", choices=list(COMPANIES))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "question",
        nargs="?",
        default="What risks does the company face from its global supply chain?",
    )
    args = parser.parse_args()

    index = load_index(args.ticker)

    print(f"\n{index.company} 10-K filed {index.filing_date}")
    print("Question:", args.question)
    print("\n--- TOP RETRIEVED CHUNKS ---")

    for number, result in enumerate(index.search(args.question, args.top_k), start=1):
        print(f"\nResult {number} (Similarity: {result['score']:.4f})")
        print("Section:", result["section"])
        print(result["text"])
        print("-" * 80)


if __name__ == "__main__":
    main()
