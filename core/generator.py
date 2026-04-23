"""End-to-end generation with the critique loop.

Pipeline:
  1. retrieve  - pull top-k positive + top-k negative examples
  2. draft     - LLM generates an initial campaign with do/avoid context
  3. critique  - LLM reviews the draft against extracted rules and revises
                 (skipped when there are no negative examples to learn from)
  4. persist   - write the final campaign to the signal store

Returns a result dict with the campaign + transparency metadata so the UI
can show "what the system learned from your past ratings."
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from . import llm, retriever, store

SYSTEM = """You are a senior Klaviyo email strategist. You write campaigns that
ship: real segment definitions, subject lines that earn opens without clickbait,
short bodies that respect the reader's time. You always return strict JSON.

Use Klaviyo merge tag syntax where personalization helps:
  {{ first_name|default:"there" }}, {{ event.viewed_product_name }}, etc.
"""

GENERATE_TEMPLATE = """[MODE: generate]

<GOAL>
{goal}
</GOAL>

{positive_block}

{negative_block}

Return ONLY a JSON object with these keys:
  segment_name              (string, human-readable)
  segment_definition        (string, filter logic in plain language)
  subject_lines             (array of exactly 3 strings, A/B/C variants)
  preview_text              (string, <= 90 chars)
  email_body                (string, 2-4 short paragraphs)
  send_time_recommendation  (string, e.g. "Tuesday 10am local")
"""

CRITIQUE_TEMPLATE = """[MODE: critique]

You are reviewing a draft Klaviyo campaign against rules learned from past
low-rated outputs. Apply the rules; if the draft already complies, leave it.

<DRAFT>
{draft}
</DRAFT>

<RULES>
{rules}
</RULES>

Return ONLY a JSON object:
  critique_notes  (array of strings, what you changed and why)
  revised         (the full campaign JSON, with the same keys as the draft)
"""


def _format_examples(examples: list[Any], tag: str) -> str:
    if not examples:
        return ""
    lines = [f"<EXAMPLES_{tag}>"]
    for i, ex in enumerate(examples, 1):
        lines.append(f'[EXAMPLE id={ex.gen_id} rating={ex.avg_rating:.1f} similarity={ex.similarity:.2f}]')
        lines.append(f"goal: {ex.goal}")
        lines.append(f"output: {json.dumps(ex.output, indent=2)}")
        lines.append("[/EXAMPLE]")
    lines.append(f"</EXAMPLES_{tag}>")
    return "\n".join(lines)


def _extract_rules(negatives: list[Any]) -> list[str]:
    """Derive 'avoid' rules from the negative pool.

    For the demo we use a small heuristic + the structural fact that these
    examples were low-rated. In a fuller build this would be an LLM call that
    diffs positive vs negative pools and writes natural-language rules.
    """
    rules = [
        "Subject lines should include a personalization merge tag (e.g. {{ first_name|default:\"there\" }}) when it fits naturally.",
        "Email body must be specific to the segment - no generic 'check this out' filler.",
        "Avoid hype phrases that scored poorly in past ratings (e.g. \"Don't miss out!\", \"Act now!\").",
    ]
    # Surface concrete patterns from negative examples as additional guidance.
    for ex in negatives[:2]:
        body = ex.output.get("email_body", "")
        if "Don't miss out" in body:
            rules.append('Concrete example to avoid: phrases like "Don\'t miss out!" appeared in a campaign rated {:.1f}.'.format(ex.avg_rating))
    return rules


def generate(goal: str, run_critique: bool = True) -> dict[str, Any]:
    """Run the full loop and persist the result."""
    pools = retriever.retrieve(goal)
    positives = pools["positive"]
    negatives = pools["negative"]

    prompt = GENERATE_TEMPLATE.format(
        goal=goal.strip(),
        positive_block=_format_examples(positives, "POSITIVE"),
        negative_block=_format_examples(negatives, "NEGATIVE"),
    )
    draft = llm.call_llm_json(prompt, system=SYSTEM)

    critique_notes: list[str] = []
    final = draft
    if run_critique and negatives:
        rules = _extract_rules(negatives)
        critique_prompt = CRITIQUE_TEMPLATE.format(
            draft=json.dumps(draft, indent=2),
            rules="\n".join(f"- {r}" for r in rules),
        )
        critique = llm.call_llm_json(critique_prompt, system=SYSTEM)
        critique_notes = critique.get("critique_notes", [])
        final = critique.get("revised", draft)

    gen_id = store.insert_generation(goal, final, is_seed=False)
    return {
        "gen_id": gen_id,
        "goal": goal,
        "output": final,
        "examples_used": {
            "positive": [asdict(e) for e in positives],
            "negative": [asdict(e) for e in negatives],
        },
        "critique_notes": critique_notes,
        "critique_ran": bool(run_critique and negatives),
    }


def generate_without_loop(goal: str) -> dict[str, Any]:
    """Bypass the loop entirely - used by the eval harness for the 'before' baseline.

    No retrieval, no critique. Just the goal. Result is NOT persisted to the
    signal store (eval mustn't pollute the corpus).
    """
    prompt = GENERATE_TEMPLATE.format(
        goal=goal.strip(),
        positive_block="",
        negative_block="",
    )
    draft = llm.call_llm_json(prompt, system=SYSTEM)
    return {
        "gen_id": None,
        "goal": goal,
        "output": draft,
        "examples_used": {"positive": [], "negative": []},
        "critique_notes": [],
        "critique_ran": False,
    }
