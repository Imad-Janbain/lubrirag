"""Step 6 - Extract experimental measurements from the chunks into a validated table."""

import json
import re

from pydantic import BaseModel, ConfigDict, ValidationError

from lubrirag.config import CHAT_MODEL, DATA_DIR, PROVIDER, client


class Measurement(BaseModel):
    model_config = ConfigDict(coerce_numbers_to_str=True)  # accept 0.06 as well as "0.06"

    additive: str  # e.g. "MoDTC", "ZDDP"
    concentration: str | None = None  # kept as written, e.g. "0.5 wt%"
    base_oil: str | None = None
    test: str | None = None  # e.g. "four-ball", "SRV", "MTM"
    property: str  # e.g. "friction coefficient", "wear scar diameter"
    value: str
    conditions: str | None = None  # temperature, load, speed...
    evidence: str  # exact sentence of the text containing the value


class Extraction(BaseModel):
    measurements: list[Measurement]


PROMPT = """Extract the experimental measurements on lubricant additives from the text below.
Rules: keep only values written explicitly in the text; never invent; copy the exact sentence into "evidence".
Answer only with JSON: {"measurements": [{"additive": ..., "concentration": ..., "base_oil": ..., "test": ...,
"property": ..., "value": ..., "conditions": ..., "evidence": ...}]}. If there is no measurement: {"measurements": []}.

Text:
"""

KEYWORDS = re.compile(r"friction|wear|COF|coefficient", re.IGNORECASE)


def parse_extraction(content: str) -> list[Measurement]:
    """Parse and validate the model output (tolerates text around the JSON object)."""
    match = re.search(r"\{.*\}", content, re.DOTALL)
    return Extraction.model_validate(json.loads(match.group(0) if match else content)).measurements


def evidence_found(evidence: str, text: str) -> bool:
    """Cheap guard against invented values: is the quoted evidence really in the source text?"""
    return re.sub(r"\s+", " ", evidence[:60]).lower() in text.lower()


def extract(text: str) -> list[Measurement]:
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": PROMPT + text}],
    )
    return parse_extraction(resp.choices[0].message.content)


def main(limit: int | None = None) -> None:
    import pandas as pd

    from lubrirag.index import load_chunks

    chunks = load_chunks(DATA_DIR / "chunks.jsonl")
    candidates = [c for c in chunks if KEYWORDS.search(c["text"]) and re.search(r"\d", c["text"])]
    if limit:
        candidates = candidates[:limit]
    print(f"{len(candidates)} candidate passages out of {len(chunks)}")

    rows, failures = [], 0
    for i, c in enumerate(candidates, start=1):
        try:
            for m in extract(c["text"]):
                rows.append({**m.model_dump(), "evidence_found": evidence_found(m.evidence, c["text"]),
                             "file": c["file"], "doi": c["doi"], "page": c["page"], "extracted_by": PROVIDER})
        except (ValidationError, json.JSONDecodeError):
            failures += 1
        print(f"{i}/{len(candidates)} passages processed", end="\r")

    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates(subset=["additive", "property", "value", "file"])
    out = DATA_DIR / "measurements.csv"
    df.to_csv(out, index=False)
    print(f"\n{len(df)} measurements written to {out}, {failures} invalid model answers")
    if len(df):
        print(f"evidence found in source text: {df['evidence_found'].mean():.0%}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="process only the first N passages (for testing)")
    main(parser.parse_args().limit)
