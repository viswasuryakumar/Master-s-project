"""Settings from environment variables, optionally loaded from a .env file in the project root.

.env example (see .env.example):
    OPENAI_API_KEY=your-key
    OPENAI_MODEL=your-model-id
    OPENAI_BASE_URL=https://api.openai.com/v1      # optional; any compatible /responses endpoint
The key is never printed or written to disk.
"""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_env(path=None):
    """Minimal .env reader (KEY=VALUE per line). Real environment variables win over the file."""
    p = Path(path) if path else ROOT / ".env"
    if not p.exists():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    model: str | None
    base_url: str
    timeout_s: float
    max_retries: int
    cache_dir: Path


def get_settings() -> Settings:
    load_env()
    return Settings(
        api_key=os.environ.get("OPENAI_API_KEY") or None,
        model=os.environ.get("OPENAI_MODEL") or None,
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        timeout_s=float(os.environ.get("RAG_TIMEOUT_S", "60")),
        max_retries=int(os.environ.get("RAG_MAX_RETRIES", "3")),
        cache_dir=Path(os.environ.get("RAG_CACHE_DIR", str(ROOT / "data" / "rag_cache"))),
    )
