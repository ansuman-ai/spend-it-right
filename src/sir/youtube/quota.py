"""YouTube Data API quota accounting.

The API allows 10,000 units a day per project, reset at midnight Pacific
time. Units are charged before each request, so a crash never under-counts.
Ingest stops short of a reserve that only the snapshot job may spend, so the
time-series collection is never starved by bulk ingestion.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")

COSTS = {
    "search": 100,
    "videos": 1,
    "channels": 1,
    "playlistItems": 1,
    "commentThreads": 1,
}


class QuotaExhausted(RuntimeError):
    """Raised when today's budget (or the API itself) says stop."""


class QuotaTracker:
    def __init__(self, con: sqlite3.Connection, daily_limit: int, reserve: int):
        self.con = con
        self.daily_limit = daily_limit
        self.reserve = reserve

    @staticmethod
    def today() -> str:
        return datetime.now(PACIFIC).date().isoformat()

    def used(self) -> int:
        row = self.con.execute(
            "SELECT units FROM quota_log WHERE pacific_date = ?", (self.today(),)
        ).fetchone()
        return int(row["units"]) if row else 0

    def remaining(self, allow_reserve: bool = False) -> int:
        cap = self.daily_limit if allow_reserve else self.daily_limit - self.reserve
        return max(0, cap - self.used())

    def charge(self, endpoint: str, allow_reserve: bool = False) -> int:
        cost = COSTS.get(endpoint, 1)
        if cost > self.remaining(allow_reserve):
            raise QuotaExhausted(
                f"daily budget reached: used {self.used()}/{self.daily_limit} "
                f"(reserve {self.reserve}, allow_reserve={allow_reserve})"
            )
        self.con.execute(
            "INSERT INTO quota_log (pacific_date, units) VALUES (?, ?) "
            "ON CONFLICT(pacific_date) DO UPDATE SET units = units + excluded.units",
            (self.today(), cost),
        )
        self.con.commit()
        return cost

    def mark_exhausted(self) -> None:
        """The API said the quota is gone: record it so later runs stop early."""
        self.con.execute(
            "INSERT INTO quota_log (pacific_date, units) VALUES (?, ?) "
            "ON CONFLICT(pacific_date) DO UPDATE SET units = MAX(units, excluded.units)",
            (self.today(), self.daily_limit),
        )
        self.con.commit()
