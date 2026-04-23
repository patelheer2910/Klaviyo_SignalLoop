"""Seed the signal store from data/seeds.json.

Idempotent-ish: by default, only seeds when the corpus is empty. Pass
``--reset`` to wipe and reseed. Run with::

    python -m scripts.seed_db
    python -m scripts.seed_db --reset
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core import store

SEEDS_PATH = Path(__file__).resolve().parent.parent / "data" / "seeds.json"


def seed(reset: bool = False) -> int:
    if reset:
        store.reset_db()
    else:
        store.init_db()
        if store.stats()["total_generations"] > 0:
            return 0
    seeds = json.loads(SEEDS_PATH.read_text())
    store.bulk_insert_seeds(seeds)
    return len(seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="wipe DB before seeding")
    args = parser.parse_args()
    n = seed(reset=args.reset)
    if n == 0:
        print("Corpus already populated; nothing to do. Use --reset to wipe.")
    else:
        s = store.stats()
        print(f"Inserted {n} seed campaigns. Corpus now has "
              f"{s['total_generations']} generations / {s['total_ratings']} ratings.")
