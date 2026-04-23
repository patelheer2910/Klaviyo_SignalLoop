"""SQLite signal store.

Two tables:
  generations  - every campaign the system produces (incl. pre-seeded ones)
  ratings      - per-component user feedback on those generations

Everything else in the loop reads from these two tables. Keep the surface
small on purpose: every new column is a new failure mode at demo time.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

# Override with SIGNAL_LOOP_DB env var if you want to put the DB elsewhere
# (useful when the project lives on a network mount or sandboxed FS that
# doesn't play nicely with SQLite locking).
_DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "signals.db"
DB_PATH = Path(os.environ.get("SIGNAL_LOOP_DB", _DEFAULT_DB))

VALID_COMPONENTS = {"segment", "subjects", "body", "overall"}


SCHEMA = """
CREATE TABLE IF NOT EXISTS generations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    goal        TEXT NOT NULL,
    output_json TEXT NOT NULL,
    is_seed     INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS ratings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    gen_id     INTEGER NOT NULL,
    component  TEXT NOT NULL,
    rating     INTEGER NOT NULL,
    created_at REAL NOT NULL,
    FOREIGN KEY (gen_id) REFERENCES generations(id)
);

CREATE INDEX IF NOT EXISTS idx_ratings_gen_id ON ratings(gen_id);
CREATE INDEX IF NOT EXISTS idx_generations_created ON generations(created_at);
"""


@contextmanager
def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with _conn() as c:
        c.executescript(SCHEMA)


def insert_generation(goal: str, output: dict, is_seed: bool = False) -> int:
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO generations (goal, output_json, is_seed, created_at) VALUES (?, ?, ?, ?)",
            (goal, json.dumps(output), int(is_seed), time.time()),
        )
        return int(cur.lastrowid)


def insert_rating(gen_id: int, component: str, rating: int) -> None:
    if component not in VALID_COMPONENTS:
        raise ValueError(f"component must be one of {VALID_COMPONENTS}")
    if not 1 <= rating <= 5:
        raise ValueError("rating must be 1-5")
    with _conn() as c:
        c.execute(
            "INSERT INTO ratings (gen_id, component, rating, created_at) VALUES (?, ?, ?, ?)",
            (gen_id, component, rating, time.time()),
        )


def get_generation(gen_id: int):
    with _conn() as c:
        row = c.execute(
            "SELECT id, goal, output_json, is_seed, created_at FROM generations WHERE id = ?",
            (gen_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "id": row["id"],
        "goal": row["goal"],
        "output": json.loads(row["output_json"]),
        "is_seed": bool(row["is_seed"]),
        "created_at": row["created_at"],
    }


def all_generations_with_avg() -> list:
    with _conn() as c:
        rows = c.execute(
            """
            SELECT g.id, g.goal, g.output_json, g.is_seed, g.created_at,
                   AVG(r.rating) AS avg_rating,
                   COUNT(r.id)   AS n_ratings
            FROM generations g
            LEFT JOIN ratings r ON r.gen_id = g.id
            GROUP BY g.id
            ORDER BY g.created_at ASC
            """
        ).fetchall()
    out = []
    for row in rows:
        out.append({
            "id": row["id"],
            "goal": row["goal"],
            "output": json.loads(row["output_json"]),
            "is_seed": bool(row["is_seed"]),
            "avg_rating": float(row["avg_rating"]) if row["avg_rating"] is not None else None,
            "n_ratings": int(row["n_ratings"]),
            "created_at": row["created_at"],
        })
    return out


def stats() -> dict:
    with _conn() as c:
        total_gens = c.execute("SELECT COUNT(*) AS n FROM generations").fetchone()["n"]
        total_ratings = c.execute("SELECT COUNT(*) AS n FROM ratings").fetchone()["n"]
        per_component = c.execute(
            "SELECT component, AVG(rating) AS avg, COUNT(*) AS n FROM ratings GROUP BY component"
        ).fetchall()
    return {
        "total_generations": int(total_gens),
        "total_ratings": int(total_ratings),
        "per_component": {row["component"]: {"avg": float(row["avg"]), "n": int(row["n"])} for row in per_component},
    }


def reset_db() -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()
    init_db()


def bulk_insert_seeds(seeds: Iterable[dict]) -> None:
    """Each seed: {goal, output, ratings: [{component, rating}]}."""
    for seed in seeds:
        gid = insert_generation(seed["goal"], seed["output"], is_seed=True)
        for r in seed.get("ratings", []):
            insert_rating(gid, r["component"], r["rating"])
