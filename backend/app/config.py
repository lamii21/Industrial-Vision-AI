"""Backend settings, read from environment variables (prefix ``IVAI_``).

| Variable              | Default                                                    |
|-----------------------|------------------------------------------------------------|
| IVAI_DATABASE_URL     | ``sqlite:///backend/data/ivai.db`` (PostgreSQL: ``postgresql+psycopg://user:pwd@host/db``) |
| IVAI_STORAGE_DIR      | ``backend/data/images``                                    |
| IVAI_MODEL_RUN        | the default model selected in Phase 3 (seed-42 run)        |
| IVAI_DEVICE           | ``cpu``                                                    |
| IVAI_CORS_ORIGINS     | ``http://localhost:5173``                                  |
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
ENGINE_DIR = PROJECT_DIR / "ai-engine"
SELECTION_FILE = ENGINE_DIR / "reports" / "comparison" / "phase3" / "comparison.json"
DEPLOYED_SEED = 42  # fixed a priori (docs/phase_final_protocol.md): the checkpoint measured in E4


def default_model_run() -> Path:
    """Run folder of the default model chosen by the frozen Phase 3 rule (§10)."""
    if SELECTION_FILE.exists():
        sel = json.loads(SELECTION_FILE.read_text(encoding="utf-8")).get("selection", {})
        if sel.get("status") == "done":
            return ENGINE_DIR / "reports" / "experiments" / sel["chosen"] / f"seed_{DEPLOYED_SEED}"
    raise RuntimeError(f"No default model selected yet ({SELECTION_FILE}); set IVAI_MODEL_RUN.")


@dataclass
class Settings:
    database_url: str = field(default_factory=lambda: os.environ.get(
        "IVAI_DATABASE_URL", f"sqlite:///{(BACKEND_DIR / 'data' / 'ivai.db').as_posix()}"))
    storage_dir: Path = field(default_factory=lambda: Path(os.environ.get(
        "IVAI_STORAGE_DIR", BACKEND_DIR / "data" / "images")))
    model_run: str | None = field(default_factory=lambda: os.environ.get("IVAI_MODEL_RUN"))
    device: str = field(default_factory=lambda: os.environ.get("IVAI_DEVICE", "cpu"))
    cors_origins: list[str] = field(default_factory=lambda: os.environ.get(
        "IVAI_CORS_ORIGINS", "http://localhost:5173").split(","))

    def resolved_model_run(self) -> Path:
        return Path(self.model_run) if self.model_run else default_model_run()
