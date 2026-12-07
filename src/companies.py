"""Companies supported by FinRAG and helpers for locating their filings."""

from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Ticker -> company name and SEC Central Index Key (CIK)
COMPANIES = {
    "AAPL": {"name": "Apple", "cik": "0000320193"},
    "MSFT": {"name": "Microsoft", "cik": "0000789019"},
    "GOOGL": {"name": "Alphabet", "cik": "0001652044"},
    "AMZN": {"name": "Amazon", "cik": "0001018724"},
    "NVDA": {"name": "NVIDIA", "cik": "0001045810"},
}


def company_name(ticker):
    return COMPANIES[ticker.upper()]["name"]


def filing_paths(ticker):
    """All downloaded 10-K text files for a ticker, oldest first."""
    return sorted(DATA_DIR.glob(f"{ticker.upper()}_10K_*.txt"))


def latest_filing_path(ticker):
    """Most recent downloaded 10-K for a ticker (file names sort by date)."""

    paths = filing_paths(ticker)

    if not paths:
        raise FileNotFoundError(
            f"No 10-K found for {ticker} in {DATA_DIR}. "
            f"Run: python src/sec_loader.py {ticker}"
        )

    return paths[-1]


def filing_date(path):
    """'AAPL_10K_2026-11-03.txt' -> '2026-11-03'."""
    return Path(path).stem.split("_")[-1]


def available_tickers():
    """Supported tickers that have at least one downloaded filing."""
    return [ticker for ticker in COMPANIES if filing_paths(ticker)]
