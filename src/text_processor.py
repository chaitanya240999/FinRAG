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

def extract_item_sections(text):
    """Find the main SEC 10-K Item section headings."""

    sections_by_item = {}

    pattern = re.compile(
        r"^Item\s+(\d+[A-Z]?)\.\s+(.+)$",
        flags=re.MULTILINE
    )

    for match in pattern.finditer(text):
        item_number = match.group(1)
        item_title = match.group(2).strip()

        sections_by_item[item_number] = {
            "item": item_number,
            "title": item_title,
            "position": match.start()
        }

    return sorted(
    sections_by_item.values(),
    key=lambda section: section["position"]
)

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

def create_chunks_with_metadata(text, chunk_size=1200, overlap=200):
    """Split filing text into chunks and attach the SEC Item section."""

    sections = extract_item_sections(text)
    chunks = []

    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Avoid ending in the middle of a word
        if end < len(text):
            while end > start and not text[end].isspace():
                end -= 1

        chunk_text = text[start:end].strip()

        # Find which SEC section this chunk belongs to
        current_section = None

        for section in sections:
            if section["position"] <= start:
                current_section = section
            else:
                break

        if chunk_text:
            if current_section:
                section_name = (
                    f"Item {current_section['item']}: "
                    f"{current_section['title']}"
                )
            else:
                section_name = "Front Matter"

            chunks.append({
                "text": chunk_text,
                "section": section_name
            })

        if end == len(text):
            break

        start = max(0, end - overlap)

        # Avoid starting in the middle of a word
        while start < end and start > 0 and not text[start - 1].isspace():
            start += 1

    return chunks
def main():

    filing_path = DATA_DIR / "AAPL_10K_2025-10-31.txt"

    raw_text = filing_path.read_text(encoding="utf-8")

    cleaned_text = clean_text(raw_text)
    sections = extract_item_sections(cleaned_text)
    print("\n--- DETECTED SECTIONS ---")
    for section in sections:
        print(
            f"Item {section['item']}: "
            f"{section['title']}"
    )

    chunks = create_chunks(cleaned_text)
    metadata_chunks = create_chunks_with_metadata(cleaned_text)
    print("\n--- SAMPLE METADATA CHUNKS ---")
    for chunk in metadata_chunks:
        if chunk["section"] == "Item 1A: Risk Factors":
            print("Section:", chunk["section"])
            print("Text:", chunk["text"][:500])
            break

    print("Raw characters:", len(raw_text))
    print("Cleaned characters:", len(cleaned_text))
    print("Number of chunks:", len(chunks))

    print("\n--- SAMPLE CHUNK ---\n")
    print(chunks[0])


if __name__ == "__main__":
    main()