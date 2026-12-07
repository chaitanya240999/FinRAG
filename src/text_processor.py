import re
import sys
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# Standard 10-K Item names. Companies format their headings differently
# (and HTML conversion can split them mid-word, e.g. "UNRESOLVE" / "D STAFF
# COMMENTS"), so we always label chunks with these canonical names.
ITEM_TITLES = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity",
    "6": "Reserved",
    "7": "Management's Discussion and Analysis of Financial Condition and Results of Operations",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements With Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners and Management",
    "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}

# Order in which Items appear in a 10-K
ITEM_ORDER = list(ITEM_TITLES.keys())

# "Item 1A." / "ITEM 1A. RIS" / "Item 12" / "Item 1B, 1C" at the start of a line
ITEM_HEADING_PATTERN = re.compile(
    r"^item\s+(\d{1,2}[a-c]?)\b(\s*\.)?",
    flags=re.MULTILINE | re.IGNORECASE
)

# Table-of-contents entries sit very close together; real sections do not.
TOC_MAX_GAP = 400
TOC_MIN_ENTRIES = 5


def clean_text(text):
    """Remove SEC/XBRL header noise and normalize filing whitespace."""

    # Find the beginning of the human-readable SEC filing.
    marker_match = re.search(
        r"UNITED\s+STATES\s+SECURITIES\s+AND\s+EXCHANGE\s+COMMISSION",
        text,
        flags=re.IGNORECASE
    )

    if marker_match:
        text = text[marker_match.start():]
    else:
        print("Warning: SEC filing heading was not found.")

    # Non-breaking and other unicode spaces -> regular spaces
    text = re.sub(r"[  -​  　]", " ", text)

    # Replace multiple spaces/tabs with one space
    text = re.sub(r"[ \t]+", " ", text)

    # Replace 3 or more newlines with 2 newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def _find_heading_candidates(text):
    """
    Return (position, item_number, has_period) for every line starting with
    'Item N'. Real headings are written "Item 1A." while running page
    headers are often just "Item 1A", so the period is kept as a signal.
    """

    candidates = []

    for match in ITEM_HEADING_PATTERN.finditer(text):
        item_number = match.group(1).upper()
        if item_number in ITEM_TITLES:
            candidates.append(
                (match.start(), item_number, match.group(2) is not None)
            )

    return candidates


def _find_toc_end(candidates):
    """
    Locate the end of the table of contents.

    The TOC is the first run of several Item headings that are each within
    a few hundred characters of the next. Returns 0 if no TOC is found.
    """

    run_start = 0
    seen_items = set()

    for index in range(len(candidates) + 1):
        run_broken = index == len(candidates) or (
            index > run_start
            and (
                candidates[index][0] - candidates[index - 1][0] > TOC_MAX_GAP
                # The TOC lists each Item once; a repeat means the
                # real sections have started.
                or candidates[index][1] in seen_items
            )
        )

        if run_broken:
            if index - run_start >= TOC_MIN_ENTRIES:
                return candidates[index - 1][0] + 1
            run_start = index
            seen_items = set()

        if index < len(candidates):
            seen_items.add(candidates[index][1])

    return 0


def extract_item_sections(text):
    """
    Find where each 10-K Item section starts.

    Works across filing styles by:
      1. skipping the table of contents (a dense cluster of Item headings),
      2. walking Items in their standard order and taking the first heading
         for each Item that appears after the previous Item's heading.
         Repeated page headers ("Item 1A" at the top of every page) come
         after the real heading, so they are ignored.
    """

    candidates = _find_heading_candidates(text)
    toc_end = _find_toc_end(candidates)

    sections = []
    last_position = toc_end - 1

    for item_number in ITEM_ORDER:
        later = [
            (position, has_period)
            for position, candidate_item, has_period in candidates
            if candidate_item == item_number and position > last_position
        ]
        if not later:
            continue

        # Prefer a proper "Item N." heading, as long as it comes before
        # the next Item starts; otherwise use the first match.
        next_item_start = min(
            (
                position
                for position, candidate_item, _ in candidates
                if position > last_position
                and ITEM_ORDER.index(candidate_item) > ITEM_ORDER.index(item_number)
            ),
            default=len(text),
        )
        with_period = [
            position for position, has_period in later
            if has_period and position < next_item_start
        ]
        position = with_period[0] if with_period else later[0][0]

        sections.append({
            "item": item_number,
            "title": ITEM_TITLES[item_number],
            "position": position,
        })
        last_position = position

    return sections


def section_label(section):
    """Format a section dict as 'Item 1A: Risk Factors'."""

    if section is None:
        return "Front Matter"

    return f"Item {section['item']}: {section['title']}"


def _chunk_spans(text, chunk_size, overlap):
    """Yield (start, end) character spans of overlapping word-aligned chunks."""

    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Avoid ending a chunk in the middle of a word
        if end < len(text):
            while end > start and not text[end].isspace():
                end -= 1
            if end == start:
                end = min(start + chunk_size, len(text))

        yield start, end

        if end == len(text):
            break

        # Move forward while keeping some overlap
        start = max(start + 1, end - overlap)

        # Avoid starting in the middle of a word
        while start < end and not text[start - 1].isspace():
            start += 1


def create_chunks(text, chunk_size=1200, overlap=200):
    """Split filing text into overlapping chunks at word boundaries."""

    return [
        text[start:end].strip()
        for start, end in _chunk_spans(text, chunk_size, overlap)
        if text[start:end].strip()
    ]


def create_chunks_with_metadata(text, chunk_size=1200, overlap=200):
    """Split filing text into chunks and attach the SEC Item section."""

    sections = extract_item_sections(text)
    chunks = []

    for start, end in _chunk_spans(text, chunk_size, overlap):
        chunk_text = text[start:end].strip()
        if not chunk_text:
            continue

        # The section a chunk belongs to is the last one starting at or
        # before the chunk's midpoint (so a chunk straddling a heading is
        # labeled with the section that makes up most of it).
        midpoint = (start + end) // 2
        current_section = None

        for section in sections:
            if section["position"] <= midpoint:
                current_section = section
            else:
                break

        chunks.append({
            "chunk_id": len(chunks),
            "text": chunk_text,
            "section": section_label(current_section),
            "item": current_section["item"] if current_section else None,
            "start": start,
        })

    return chunks


def main():
    """Print the detected sections for one or more filings (for checking)."""

    paths = [Path(arg) for arg in sys.argv[1:]] or sorted(DATA_DIR.glob("*_10K_*.txt"))

    for filing_path in paths:
        if not filing_path.is_absolute() and not filing_path.exists():
            filing_path = DATA_DIR / filing_path

        cleaned_text = clean_text(filing_path.read_text(encoding="utf-8"))
        sections = extract_item_sections(cleaned_text)
        chunks = create_chunks_with_metadata(cleaned_text)

        print(f"\n=== {filing_path.name} ===")
        print(f"Cleaned characters: {len(cleaned_text):,} | Chunks: {len(chunks)}")

        missing = [item for item in ITEM_ORDER if item not in {s["item"] for s in sections}]
        for section in sections:
            preview = cleaned_text[section["position"]:section["position"] + 45]
            preview = preview.replace("\n", " | ")
            print(f"  {section_label(section):<70} @{section['position']:>7}  {preview!r}")
        if missing:
            print("  Missing items:", ", ".join(missing))


if __name__ == "__main__":
    main()
