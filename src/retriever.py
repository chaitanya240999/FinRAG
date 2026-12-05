from pathlib import Path

from sentence_transformers import SentenceTransformer, util

from text_processor import clean_text, create_chunks_with_metadata

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FILING_PATH = DATA_DIR / "AAPL_10K_2025-10-31.txt"

MODEL_NAME = "all-MiniLM-L6-v2"


def load_chunks():
    """Load the Apple 10-K and convert it into clean text chunks."""

    raw_text = FILING_PATH.read_text(encoding="utf-8")

    cleaned_text = clean_text(raw_text)

    chunks = create_chunks_with_metadata(cleaned_text)

    return chunks


def retrieve_chunks(question, chunks, model, chunk_embeddings, top_k=5):
    """Return the chunks most relevant to the user's question."""

    # Convert the user's question into an embedding
    question_embedding = model.encode(
        question,
        convert_to_tensor=True
    )

    # Compare the question against all filing chunks
    scores = util.cos_sim(
        question_embedding,
        chunk_embeddings
    )[0]

    # Get the indexes of the highest-scoring chunks
    top_results = scores.topk(k=top_k)

    results = []

    for score, index in zip(
        top_results.values,
        top_results.indices
    ):
        chunk = chunks[int(index)]
        results.append({
            "score": float(score),
            "text": chunk["text"],
            "section": chunk["section"],
        })

    return results


def main():

    print("Loading Apple 10-K chunks...")

    chunks = load_chunks()

    print("Number of chunks:", len(chunks))

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Creating chunk embeddings...")

    chunk_texts = [chunk["text"] for chunk in chunks]
    
    chunk_embeddings = model.encode(
        chunk_texts,
        convert_to_tensor=True,
        show_progress_bar=True
        )

    question = (
        "What risks does Apple face from its global supply chain?"
    )

    print("\nQuestion:")
    print(question)

    results = retrieve_chunks(
        question,
        chunks,
        model,
        chunk_embeddings
    )

    print("\n--- TOP RETRIEVED CHUNKS ---")

    for number, result in enumerate(results, start=1):

        print(
            f"\nResult {number} "
            f"(Similarity: {result['score']:.4f})"
        )

        print("Section:", result["section"])
        print(result["text"])

        print("-" * 80)


if __name__ == "__main__":
    main()