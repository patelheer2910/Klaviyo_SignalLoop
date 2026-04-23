"""Held-out evaluation harness with LLM-as-judge.

Runs each held-out goal through:
  - generate_without_loop  -> 'before' baseline (no retrieval, no critique)
  - generate (full loop)   -> 'after' (positive + negative + critique)

Scores both with the same rubric and returns deltas. This is the credible
metric: user-facing rating averages are circular (users rate what they asked
for); held-out evaluation by an independent judge is not.

NOTE: full-loop runs persist to the signal store by default. The eval calls
the *_without_loop variant for the baseline AND wraps the 'after' generate
in a transaction-like cleanup so we don't pollute the corpus during eval.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from . import generator, llm, store

EVAL_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_set.json"

JUDGE_TEMPLATE = """[MODE: judge]

You are an expert email marketing reviewer judging a Klaviyo campaign against
a goal. Score 1-5 on three dimensions. Be honest and consistent.

Rubric:
  specificity   - 1 if generic/vague, 5 if tightly tailored to the goal and segment
  brand_fit     - 1 if hype-y or off-tone, 5 if measured, on-brand, respectful
  actionability - 1 if recipient unclear what to do, 5 if next step is obvious

<GOAL>
{goal}
</GOAL>

<OUTPUT>
{output}
</OUTPUT>

Return ONLY a JSON object:
  specificity   (int 1-5)
  brand_fit     (int 1-5)
  actionability (int 1-5)
  notes         (string, one sentence)
"""


def load_eval_goals() -> list[str]:
    return json.loads(EVAL_PATH.read_text())["goals"]


def judge(goal: str, output: dict[str, Any]) -> dict[str, Any]:
    prompt = JUDGE_TEMPLATE.format(goal=goal, output=json.dumps(output, indent=2))
    return llm.call_llm_json(prompt)


def _delete_generation(gen_id: int) -> None:
    """Used to keep eval runs from polluting the signal store."""
    with sqlite3.connect(store.DB_PATH) as conn:
        conn.execute("DELETE FROM ratings WHERE gen_id = ?", (gen_id,))
        conn.execute("DELETE FROM generations WHERE id = ?", (gen_id,))


def run_eval() -> dict[str, Any]:
    """Run the full eval and return aggregated before/after scores."""
    goals = load_eval_goals()
    rows = []
    for goal in goals:
        before = generator.generate_without_loop(goal)
        after = generator.generate(goal, run_critique=True)

        before_scores = judge(goal, before["output"])
        after_scores = judge(goal, after["output"])

        # Eval shouldn't pollute the store - clean up the persisted 'after'.
        if after.get("gen_id"):
            _delete_generation(after["gen_id"])

        rows.append({
            "goal": goal,
            "before": before_scores,
            "after": after_scores,
            "examples_used": {
                "positive_count": len(after["examples_used"]["positive"]),
                "negative_count": len(after["examples_used"]["negative"]),
            },
            "critique_ran": after["critique_ran"],
        })

    def avg(rows_, side, key):
        vals = [r[side][key] for r in rows_ if isinstance(r[side].get(key), (int, float))]
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    summary = {
        "n_goals": len(goals),
        "before": {
            "specificity": avg(rows, "before", "specificity"),
            "brand_fit": avg(rows, "before", "brand_fit"),
            "actionability": avg(rows, "before", "actionability"),
        },
        "after": {
            "specificity": avg(rows, "after", "specificity"),
            "brand_fit": avg(rows, "after", "brand_fit"),
            "actionability": avg(rows, "after", "actionability"),
        },
    }
    summary["delta"] = {
        k: round(summary["after"][k] - summary["before"][k], 2)
        for k in ("specificity", "brand_fit", "actionability")
    }
    return {"summary": summary, "rows": rows}
