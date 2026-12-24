"""Creator anonymisation.

The brief asks that creator names are hidden in anything submitted. Every
channel gets a stable pseudonym derived from a secret salt kept in the local
data folder (never committed), so outputs never carry real names or IDs.
"""

from __future__ import annotations

import hashlib
import os
import secrets
from pathlib import Path

SALT_FILE = ".anon_salt"


def get_salt(data_dir: Path) -> str:
    env = os.getenv("ANON_SALT")
    if env:
        return env
    path = data_dir / SALT_FILE
    if path.exists():
        return path.read_text().strip()
    data_dir.mkdir(parents=True, exist_ok=True)
    salt = secrets.token_hex(32)
    path.write_text(salt)
    return salt


def anon_id(channel_id: str, salt: str) -> str:
    digest = hashlib.sha256(f"{salt}:{channel_id}".encode()).hexdigest()
    return f"cr_{digest[:12]}"
