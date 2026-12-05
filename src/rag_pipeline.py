import os

from dotenv import load_dotenv
from google import genai

from retriever import load_chunks, retrieve_chunks, MODEL_NAME
from sentence_transformers import SentenceTransformer


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY was not found in .env")

client = genai.Client(api_key=api_key)
def build_context(results):
    """Combine retrieved SEC chunks into context for Gemini."""

    context_parts = []

    for number, result in enumerate(results, start=1):
        context_parts.append(
            f"Source {number}\n"
            f"SEC Section: {result['section']}\n"
            f"Evidence:\n{result['text']}"
            )

    return "\n\n".join(context_parts)
def generate_answer(question, results):
    """Generate an answer using only the retrieved SEC evidence."""

    context = build_context(results)

    prompt = f"""
You are a financial research assistant analyzing an SEC 10-K filing.

Answer the user's question using only the SEC filing evidence provided below.

Your goal is to provide useful, evidence-grounded information for an investor.

Structure your answer using these sections:

1. Key Risks
   Identify the most important risks related to the question.

2. Potential Financial Impact
   Explain how these risks could potentially affect revenue, costs,
   margins, operations, or financial performance.
   Only state impacts supported by the provided evidence.
   Clearly describe uncertain impacts as potential impacts.

3. Investor Takeaway
   Summarize what an investor should pay attention to based on the
   provided filing evidence. Do not give buy, sell, or hold advice.

4. Supporting Evidence
   List only the sources that were actually used to support claims
   in your answer.

   For each source, include both the source number and its SEC section.

   Example format:
   - Source 1 — Item 1A: Risk Factors
   - Source 2 — Item 7: Management's Discussion and Analysis

   Do not list a source unless you cited it somewhere in the analysis.
Rules:
- Use only the SEC filing evidence provided below.
- Do not use outside information.
- Do not invent financial impacts.
- Do not provide investment recommendations.
- If the evidence is insufficient, clearly say so.
- Cite the relevant source numbers.
- Every source listed under Supporting Evidence must be cited at least
  once in Key Risks, Potential Financial Impact, or Investor Takeaway.
- In Supporting Evidence, include the SEC section exactly as provided
  with each source.
Question:
{question}

SEC Filing Evidence:
{context}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text

def main():
    question = "What risks could affect Apple's future revenue and profitability?"

    print("Loading SEC filing chunks...")
    chunks = load_chunks()

    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    print("Creating embeddings...")
    chunk_texts = [chunk["text"] for chunk in chunks]
    chunk_embeddings = model.encode(
        chunk_texts,
        convert_to_tensor=True,
        show_progress_bar=True
)

    print("Retrieving relevant SEC evidence...")
    results = retrieve_chunks(
        question,
        chunks,
        model,
        chunk_embeddings,
        top_k=5
    )

    print("\nGenerating Gemini answer...")
    answer = generate_answer(question, results)

    print("\n--- FINRAG ANSWER ---\n")
    print(answer)


if __name__ == "__main__":
    main()