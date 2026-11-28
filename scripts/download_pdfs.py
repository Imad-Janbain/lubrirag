"""Download the open-access PDFs listed in data/sources.csv (column pdf_url) into data/pdfs/.

Some publishers block scripted downloads. If a file fails, download it from its DOI page
in a browser and save it in data/pdfs/ under the name given in the `file` column.
"""

import csv
import urllib.request
from pathlib import Path

DATA_DIR = Path("data")
PDF_DIR = DATA_DIR / "pdfs"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 Safari/605.1.15"}


def main() -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "sources.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        target = PDF_DIR / row["file"]
        if target.exists():
            print(f"[ok]   {row['file']} already present")
            continue
        try:
            req = urllib.request.Request(row["pdf_url"], headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as resp:
                content = resp.read()
            if not content.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
            target.write_bytes(content)
            print(f"[done] {row['file']}")
        except Exception as exc:  # noqa: BLE001 - report and continue with the next file
            print(f"[fail] {row['file']}: {exc} -> download it manually from https://doi.org/{row['doi']}")


if __name__ == "__main__":
    main()
