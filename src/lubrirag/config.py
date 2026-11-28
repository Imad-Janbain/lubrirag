"""Central configuration: LLM provider, model names and data paths.

Both Ollama (local) and Mistral (API) expose an OpenAI-compatible endpoint,
so a single client works for both. Switch with PROVIDER=ollama|mistral.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DATA_DIR = Path(os.getenv("LUBRIRAG_DATA_DIR", "data"))
PDF_DIR = DATA_DIR / "pdfs"
CHROMA_DIR = Path(os.getenv("LUBRIRAG_CHROMA_DIR", "chroma_db"))
PROVIDER = os.getenv("PROVIDER", "ollama").strip().lower()


def _build_client() -> tuple[OpenAI, str, str]:
    if PROVIDER == "mistral":
        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY is missing: add it to your .env file (never commit it).")
        return (
            OpenAI(base_url="https://api.mistral.ai/v1", api_key=api_key),
            os.getenv("MISTRAL_CHAT_MODEL", "mistral-small-latest"),
            os.getenv("MISTRAL_EMBED_MODEL", "mistral-embed"),
        )
    if PROVIDER == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/v1"
        return (
            OpenAI(base_url=base_url, api_key="ollama"),  # Ollama ignores the key
            os.getenv("OLLAMA_CHAT_MODEL", "llama3.1:8b"),
            os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        )
    raise ValueError(f"Unknown PROVIDER '{PROVIDER}': use 'ollama' or 'mistral'.")


client, CHAT_MODEL, EMBED_MODEL = _build_client()


if __name__ == "__main__":
    reply = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": "Say hello in one short sentence."}],
    )
    print(f"{PROVIDER} / {CHAT_MODEL} -> {reply.choices[0].message.content}")
