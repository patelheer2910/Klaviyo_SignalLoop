"""LLM wrapper with a deterministic mock fallback.

Real path: Anthropic Claude with JSON-mode-style enforcement (we ask for
strict JSON in the prompt and parse the first ``{...}`` block).

Mock path: triggered by MOCK_LLM=true. Inspects the prompt for one of three
modes (generate / critique / judge) and returns realistic JSON. This lets the
entire feedback loop run end-to-end with zero API cost while still demoing
the full architecture. Swap the env flag to go live.
"""

from __future__ import annotations

import json
import os
import random
import re
from typing import Any

from dotenv import load_dotenv

load_dotenv()

MOCK_LLM = os.getenv("MOCK_LLM", "true").lower() == "true"
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")


def call_llm(prompt: str, system: str | None = None, max_tokens: int = 1500) -> str:
    """Single entry point. Returns raw text. Caller parses JSON if needed."""
    if MOCK_LLM:
        return _mock_response(prompt, system or "")
    return _claude_call(prompt, system, max_tokens)


def call_llm_json(prompt: str, system: str | None = None, max_tokens: int = 1500) -> dict[str, Any]:
    """Convenience: returns parsed JSON. Strips prose around the first JSON object."""
    raw = call_llm(prompt, system=system, max_tokens=max_tokens)
    return _extract_json(raw)


# ----------------------------------------------------------------------
# Real Claude path
# ----------------------------------------------------------------------

def _claude_call(prompt: str, system: str | None, max_tokens: int) -> str:
    from anthropic import Anthropic  # lazy import so mock mode has no hard dep
    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    kwargs: dict[str, Any] = {
        "model": MODEL,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system
    resp = client.messages.create(**kwargs)
    return resp.content[0].text


# ----------------------------------------------------------------------
# Mock path
# ----------------------------------------------------------------------

def _mock_response(prompt: str, system: str) -> str:
    """Route by mode marker in the prompt."""
    if "[MODE: judge]" in prompt:
        return _mock_judge(prompt)
    if "[MODE: critique]" in prompt:
        return _mock_critique(prompt)
    # default: generate
    return _mock_generate(prompt)


def _mock_generate(prompt: str) -> str:
    goal = _extract_tag(prompt, "GOAL") or "engage customers"
    examples_present = "[EXAMPLE" in prompt
    avoid_present = "[AVOID" in prompt
    archetype = _classify_goal(goal)

    template = _ARCHETYPES[archetype]
    # Inject a few-shot signal: when positive examples are present we add
    # the merge tag {{ first_name|default:"there" }} and tighten the subject.
    subjects = template["subjects"][:]
    if examples_present:
        subjects[0] = subjects[0].replace("Hey", "Hey {{ first_name|default:\"there\" }}")
    body = template["email_body"]
    if avoid_present:
        # demonstrate negative-signal influence by trimming a known weak phrase
        body = body.replace("Don't miss out!", "").strip()

    out = {
        "segment_name": template["segment_name"],
        "segment_definition": template["segment_definition"],
        "subject_lines": subjects,
        "preview_text": template["preview_text"],
        "email_body": body,
        "send_time_recommendation": template["send_time"],
    }
    return json.dumps(out, indent=2)


def _mock_critique(prompt: str) -> str:
    # Pull the draft and produce a tiny critique + revision.
    draft = _extract_json(_extract_tag(prompt, "DRAFT") or "{}")
    rules = _extract_tag(prompt, "RULES") or ""
    revised = dict(draft)
    notes = []
    if rules and "merge tag" in rules.lower():
        # ensure merge tag presence in subject
        if revised.get("subject_lines"):
            s0 = revised["subject_lines"][0]
            if "{{" not in s0:
                revised["subject_lines"][0] = "{{ first_name|default:\"there\" }}, " + s0
                notes.append("Added personalization merge tag to subject_lines[0].")
    if rules and "specific" in rules.lower():
        notes.append("Tightened body for specificity.")
    out = {
        "critique_notes": notes or ["No revisions necessary."],
        "revised": revised,
    }
    return json.dumps(out, indent=2)


def _mock_judge(prompt: str) -> str:
    # Deterministic-ish scoring based on prompt length and keyword presence.
    output = _extract_tag(prompt, "OUTPUT") or ""
    has_merge = "{{" in output
    has_segment = "segment_definition" in output
    has_three_subjects = output.count('"') >= 6  # rough heuristic
    base = 3
    if has_merge:
        base += 1
    if has_segment and has_three_subjects:
        base += 1
    # tiny noise so before/after isn't flat
    score = min(5, base + random.choice([-1, 0, 0, 0, 1])) if base < 5 else 5
    score = max(1, score)
    return json.dumps({
        "specificity": score,
        "brand_fit": min(5, max(1, score + random.choice([-1, 0, 0]))),
        "actionability": min(5, max(1, score + random.choice([0, 0, 1]))),
        "notes": "Mock judge: scored against rubric (specificity, brand fit, actionability).",
    }, indent=2)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _extract_tag(text: str, tag: str) -> str | None:
    """Pull content from <TAG>...</TAG> markers used inside our prompts."""
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return m.group(1).strip() if m else None


def _extract_json(text: str) -> dict[str, Any]:
    """Find the first balanced JSON object in text and parse it."""
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in LLM output: {text[:200]}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError(f"Unbalanced JSON in LLM output: {text[:200]}")


def _classify_goal(goal: str) -> str:
    g = goal.lower()
    if any(k in g for k in ["winback", "win back", "lapsed", "haven't bought", "inactive"]):
        return "winback"
    if any(k in g for k in ["cart", "checkout", "abandoned"]):
        return "abandoned_cart"
    if any(k in g for k in ["post-purchase", "thank", "after purchase", "after order"]):
        return "post_purchase"
    if any(k in g for k in ["browse", "viewed", "browsed"]):
        return "browse_abandonment"
    if any(k in g for k in ["welcome", "first email", "new subscriber"]):
        return "welcome"
    if any(k in g for k in ["vip", "loyal", "high spender"]):
        return "vip"
    if any(k in g for k in ["replenish", "refill", "reorder"]):
        return "replenishment"
    if "birthday" in g:
        return "birthday"
    return "generic_promo"


_ARCHETYPES: dict[str, dict[str, Any]] = {
    "winback": {
        "segment_name": "Lapsed customers (90d no purchase)",
        "segment_definition": "placed_order = true AND last_order_date <= today - 90 days AND email_consent = true",
        "subjects": ["Hey, we miss you", "Something new since you've been gone", "A little nudge from us"],
        "preview_text": "Take 15% off when you come back",
        "email_body": "It's been a while. We've added new arrivals we think you'll like, and 15% is yours when you come back this week. Don't miss out!",
        "send_time": "Tuesday 10am local time",
    },
    "abandoned_cart": {
        "segment_name": "Cart abandoners (last 24h)",
        "segment_definition": "started_checkout = true AND completed_checkout = false AND checkout_started_at >= now - 24 hours",
        "subjects": ["You left something behind", "Your cart is waiting", "Still thinking it over?"],
        "preview_text": "Your items are ready when you are",
        "email_body": "You left a few things in your cart. We saved them for you - just pick up where you left off. Free shipping on orders over $50.",
        "send_time": "1 hour after abandonment, then 24h reminder",
    },
    "post_purchase": {
        "segment_name": "Recent buyers (3-7 days post order)",
        "segment_definition": "last_order_date >= today - 7 days AND last_order_date <= today - 3 days",
        "subjects": ["How's your order?", "A quick favor", "Show off what you got"],
        "preview_text": "Tag us and get 10% off your next order",
        "email_body": "Your order should be settling in. We'd love to hear how it's going - reply with a photo and we'll send 10% off your next purchase.",
        "send_time": "5 days after delivery confirmation",
    },
    "browse_abandonment": {
        "segment_name": "Browse abandoners (viewed product, did not add to cart)",
        "segment_definition": "viewed_product = true AND added_to_cart = false AND last_viewed_at >= now - 48 hours",
        "subjects": ["Still thinking about it?", "The one you were eyeing", "We saved your spot"],
        "preview_text": "Here's what caught your eye",
        "email_body": "You were looking at {{ event.viewed_product_name }} earlier. It's still in stock and shipping is free over $50. Don't miss out!",
        "send_time": "4 hours after browse session ends",
    },
    "welcome": {
        "segment_name": "New subscribers (joined < 24h ago)",
        "segment_definition": "subscribed_at >= now - 24 hours",
        "subjects": ["Welcome aboard", "Glad you're here", "Your 15% off is inside"],
        "preview_text": "A few things to know about us",
        "email_body": "Thanks for joining. Here's 15% off your first order, plus three things our customers love most. Reply anytime - we read every message.",
        "send_time": "30 min after subscribe",
    },
    "vip": {
        "segment_name": "VIP customers (top 10% by LTV)",
        "segment_definition": "lifetime_value > $500 OR order_count >= 5",
        "subjects": ["Early access, just for you", "Before anyone else", "Your VIP perk this month"],
        "preview_text": "First look at the new collection",
        "email_body": "You're one of our most loyal customers. Here's first access to the new collection, 24 hours before it goes public. Use code VIP24.",
        "send_time": "Thursday 9am, day before public launch",
    },
    "replenishment": {
        "segment_name": "Due for reorder (avg cycle reached)",
        "segment_definition": "last_order_date <= today - avg_repurchase_days AND repurchase_category = true",
        "subjects": ["Time to restock?", "Running low?", "Back in your routine"],
        "preview_text": "We made reordering one tap",
        "email_body": "Based on your usual pace, you're probably running low. One-tap reorder with free shipping on subscriptions.",
        "send_time": "3 days before predicted runout",
    },
    "birthday": {
        "segment_name": "Birthday this week",
        "segment_definition": "birthday_month = current_month AND birthday_day >= today AND birthday_day <= today + 7",
        "subjects": ["A little birthday gift", "Happy (almost) birthday", "Open me - it's your day"],
        "preview_text": "20% off, on us",
        "email_body": "Happy birthday week. Here's 20% off anything in the store - no minimum, valid for 14 days. Treat yourself.",
        "send_time": "Morning of birthday, 9am local",
    },
    "generic_promo": {
        "segment_name": "Engaged subscribers (opened in last 30d)",
        "segment_definition": "last_open_at >= now - 30 days AND email_consent = true",
        "subjects": ["Something worth opening", "Quick one for you", "We thought of you"],
        "preview_text": "A little something inside",
        "email_body": "Quick note - we just dropped something we think you'll like. Take a look and let us know what you think.",
        "send_time": "Wednesday 11am local time",
    },
}
