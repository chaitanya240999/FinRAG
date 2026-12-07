import os
import sys

import requests
from bs4 import BeautifulSoup


# SEC requests should identify the application/contact.
# Replace this placeholder with your own email before running.
# Set SEC_USER_AGENT in .env to override.
HEADERS = {
    "User-Agent": os.getenv(
        "SEC_USER_AGENT",
        "FinRAG project ckchirakala11@gmail.com"
    ),
    "Accept-Encoding": "gzip, deflate",
}

SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"

SEC_ARCHIVES_URL = (
    "https://www.sec.gov/Archives/edgar/data/"
    "{cik}/{accession}/{document}"
)

# Supported companies and the data folder are shared with the rest of FinRAG
from companies import COMPANIES, DATA_DIR  # noqa: E402


def get_latest_10k(cik):
    """Find the most recent 10-K filing for a company."""

    url = SEC_SUBMISSIONS_URL.format(cik=cik)

    response = requests.get(
        url,
        headers=HEADERS,
        timeout=30
    )

    response.raise_for_status()

    recent_filings = response.json()["filings"]["recent"]

    for index, form in enumerate(recent_filings["form"]):

        if form == "10-K":

            return {
                "accession_number":
                    recent_filings["accessionNumber"][index],

                "filing_date":
                    recent_filings["filingDate"][index],

                "primary_document":
                    recent_filings["primaryDocument"][index],
            }

    raise ValueError("No recent 10-K filing found.")


def download_filing(cik, filing, ticker):
    """Download the 10-K and save readable text."""

    accession = filing["accession_number"].replace("-", "")

    cik_without_zeros = str(int(cik))

    filing_url = SEC_ARCHIVES_URL.format(
        cik=cik_without_zeros,
        accession=accession,
        document=filing["primary_document"],
    )

    response = requests.get(
        filing_url,
        headers=HEADERS,
        timeout=30
    )

    response.raise_for_status()

    # Convert SEC HTML into readable text
    soup = BeautifulSoup(response.text, "html.parser")

    filing_text = soup.get_text(
        "\n",
        strip=True
    )

    # Create data folder if it doesn't already exist
    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = DATA_DIR / (
        f"{ticker}_10K_{filing['filing_date']}.txt"
    )
    output_file.write_text(
        filing_text,
        encoding="utf-8"
        )
    return output_file


def download_latest_10k(ticker):
    """Find, download and save the latest 10-K for one ticker."""

    company = COMPANIES[ticker]

    print(f"\nFinding {company['name']}'s latest 10-K on SEC EDGAR...")

    filing = get_latest_10k(company["cik"])

    print("Filing date:", filing["filing_date"])
    print("Accession number:", filing["accession_number"])

    output_file = download_filing(company["cik"], filing, ticker)

    print("Saved filing to:", output_file)

    return output_file


def main():
    """
    Usage:
        python sec_loader.py              # prompts for a ticker
        python sec_loader.py AAPL MSFT    # specific tickers
        python sec_loader.py all          # every supported company
    """

    tickers = [arg.upper() for arg in sys.argv[1:]]

    if not tickers:
        tickers = [
            input(
                f"Enter company ticker ({', '.join(COMPANIES)} or ALL): "
            ).strip().upper()
        ]

    if tickers == ["ALL"]:
        tickers = list(COMPANIES)

    for ticker in tickers:
        if ticker not in COMPANIES:
            print(f"{ticker}: company not supported.")
            continue

        download_latest_10k(ticker)


if __name__ == "__main__":
    main()
