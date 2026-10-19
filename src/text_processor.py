import re
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def clean_text(text):
    """Remove SEC/XBRL header noise and normalize filing whitespace."""

    # Find the beginning of the human-readable SEC filing.
    # \s+ allows spaces or line breaks between the words.
    marker_pattern = (
        r"UNITED\s+STATES\s+SECURITIES\s+AND\s+EXCHANGE\s+COMMISSION"
    )

    marker_match = re.search(
        marker_pattern,
        text,
        flags=re.IGNORECASE
    )

    if marker_match:
        text = text[marker_match.start():]
    else:
        print("Warning: SEC filing heading was not found.")

    # Replace multiple spaces/tabs with one space
    text = re.sub(r"[ \t]+", " ", text)

    # Replace 3 or more newlines with 2 newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def create_chunks(text, chunk_size=1200, overlap=200):
    """Split filing text into overlapping chunks at word boundaries."""

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Avoid ending a chunk in the middle of a word
        if end < len(text):
            while end > start and not text[end].isspace():
                end -= 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Stop when we reach the end of the filing
        if end == len(text):
            break

        # Move forward while keeping some overlap
        start = max(0, end - overlap)

        # Avoid starting in the middle of a word
        while start < end and start > 0 and not text[start - 1].isspace():
            start += 1

    return chunks


def main():

    filing_path = DATA_DIR / "AAPL_10K_2025-10-31.txt"

    raw_text = filing_path.read_text(encoding="utf-8")

    cleaned_text = clean_text(raw_text)

    chunks = create_chunks(cleaned_text)

    print("Raw characters:", len(raw_text))
    print("Cleaned characters:", len(cleaned_text))
    print("Number of chunks:", len(chunks))

    print("\n--- SAMPLE CHUNK ---\n")
    print(chunks[0])


if __name__ == "__main__":
    main()