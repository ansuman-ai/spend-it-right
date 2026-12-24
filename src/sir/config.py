"""Runtime settings, read from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"

load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    youtube_api_key: str | None
    data_dir: Path
    db_path: Path
    raw_dir: Path
    log_dir: Path
    daily_quota: int
    quota_reserve: int
    wiki_user_agent: str


def get_settings() -> Settings:
    data_dir = Path(os.getenv("SIR_DATA_DIR") or ROOT / "data").resolve()
    return Settings(
        youtube_api_key=os.getenv("YOUTUBE_API_KEY") or None,
        data_dir=data_dir,
        db_path=data_dir / "warehouse.sqlite",
        raw_dir=data_dir / "raw",
        log_dir=data_dir / "logs",
        daily_quota=int(os.getenv("YOUTUBE_DAILY_QUOTA", "10000")),
        quota_reserve=int(os.getenv("YOUTUBE_QUOTA_RESERVE", "800")),
        wiki_user_agent=os.getenv(
            "WIKI_USER_AGENT", "spend-it-right-research/0.1 (hackathon prototype)"
        ),
    )


@cache
def load_yaml(name: str) -> dict[str, Any]:
    with open(CONFIG_DIR / name, encoding="utf-8") as fh:
        return yaml.safe_load(fh)
