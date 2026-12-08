"""Settings: stores and limits from config.json, secrets from .env."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass
class Settings:
    stores: list[dict]
    candidates_per_product: int = 3
    min_fuzzy_score: float = 60.0
    max_llm_checks: int = 300
    min_confidence: float = 0.7
    # listings whose title contains one of these words are skipped (used / open-box are not like-for-like prices)
    exclude_keywords: list[str] = field(
        default_factory=lambda: ["open box", "used", "refurbished", "demo", "b-stock", "pre-owned"])
    request_delay_sec: float = 1.0
    max_pages_per_store: int = 10
    output_dir: Path = field(default_factory=lambda: ROOT / "output")

    # LLM (OpenAI or any OpenAI-compatible server, e.g. Ollama)
    model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    base_url: str | None = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL") or None)


def load_settings(path: Path | None = None) -> Settings:
    path = path or ROOT / "config.json"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = data.pop("output_dir", None)
    s = Settings(**data)
    if out:
        s.output_dir = (ROOT / out).resolve()
    s.output_dir.mkdir(parents=True, exist_ok=True)
    return s
