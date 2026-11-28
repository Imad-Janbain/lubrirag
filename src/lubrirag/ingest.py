"""Step 2 - Read the PDFs listed in data/sources.csv and split them into page-aware chunks."""

import csv
import json
import re
from pathlib import Path

from lubrirag.config import DATA_DIR, PDF_DIR

MIN_CHUNK_CHARS = 200


def clean(text: str) -> str:
    """Re-join words hyphenated at line ends and collapse whitespace."""
    text = re.sub(r"-\n(\w)", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


PAGE_FURNITURE = [
    re.compile(r"\b(?:Lubricants|Materials) \d{4}, \d+, \d+ \d+ of \d+\b"),  # e.g. "Lubricants 2025, 13, 1 3 of 15"
    re.compile(r"https://doi\.org/\S+"),  # DOI footer repeated on pages
]


def strip_page_furniture(text: str) -> str:
    """Remove running headers and footers that repeat on every page and add noise to retrieval."""
    for pattern in PAGE_FURNITURE:
        text = pattern.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into ~`size`-character chunks, ending on a sentence when possible."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start, end)
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        nxt = text.find(" ", end - overlap, end)  # step back by `overlap`, on a word boundary
        start = nxt + 1 if nxt != -1 else end
    return chunks


def strip_references(text: str, page_no: int) -> tuple[str, bool]:
    """Cut the bibliography, which pollutes retrieval. Returns (text, reached_references)."""
    match = re.search(r"\bReferences\b", text)
    if match and page_no > 2:
        return text[: match.start()], True
    return text, False


def load_sources(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def build_chunks(sources: dict[str, dict], pdf_dir: Path, size: int = 1000, overlap: int = 150) -> list[dict]:
    import pymupdf  # imported here so that tests of the pure functions do not need it

    records = []
    for file, meta in sources.items():
        path = pdf_dir / file
        if not path.exists():
            print(f"[skip] {file} not found in {pdf_dir}")
            continue
        with pymupdf.open(path) as doc:
            for page_no, page in enumerate(doc, start=1):
                text, stop = strip_references(strip_page_furniture(clean(page.get_text())), page_no)
                for i, chunk in enumerate(chunk_text(text, size, overlap)):
                    if len(chunk) < MIN_CHUNK_CHARS:  # headers, page numbers, captions
                        continue
                    records.append({
                        "id": f"{file}-p{page_no}-{i}",
                        "file": file,
                        "title": meta["title"],
                        "doi": meta["doi"],
                        "page": page_no,
                        "text": chunk,
                    })
                if stop:
                    break
    return records


def main(size: int = 1000, overlap: int = 150) -> None:
    records = build_chunks(load_sources(DATA_DIR / "sources.csv"), PDF_DIR, size, overlap)
    out = DATA_DIR / "chunks.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_files = len({r["file"] for r in records})
    print(f"{len(records)} chunks from {n_files} articles written to {out}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1000, help="chunk size in characters")
    parser.add_argument("--overlap", type=int, default=150, help="overlap in characters")
    args = parser.parse_args()
    main(args.size, args.overlap)
