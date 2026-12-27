from __future__ import annotations

import re

from app.schemas import HistoryTurn

FOLLOWUP_PREFIXES = (
    "what about",
    "how about",
    "and what",
    "what if",
    "how do i",
    "when is it",
    "is it",
    "does it",
    "can i",
)

PRONOUN_RE = re.compile(r"\b(it|its|that|this|they|them|those|their)\b", re.I)

PRODUCT_KEYWORDS = (
    "fixed deposit", "fd", "upi", "credit card", "neo", "luxe", "metal",
    "savings account", "personal loan", "foreclosure", "kyc", "video kyc",
    "dormant", "inactive", "mutual fund", "sip", "digital gold",
)


def resolve_standalone_query(
    message: str,
    history: list[HistoryTurn],
    max_turns: int = 4,
) -> str:
    """Resolve elliptical follow-ups into standalone search queries using recent history."""
    msg = message.strip()
    if not history:
        return msg

    recent = history[-(max_turns * 2) :]
    low = msg.lower()
    has_product = any(kw in low for kw in PRODUCT_KEYWORDS)
    is_short_followup = (
        len(msg.split()) <= 10
        and (
            low.startswith(FOLLOWUP_PREFIXES)
            or bool(PRONOUN_RE.search(low))
            or not has_product
        )
    )
    if not is_short_followup or has_product:
        return msg

    # Find the most recent user turn that establishes product/topic context
    prior_user_msgs = [t.content.strip() for t in recent if t.role == "user"]
    if not prior_user_msgs:
        return msg

    last_topic = prior_user_msgs[-1]
    # Extract key product/topic phrase from prior user turn
    matched_topics = [kw for kw in PRODUCT_KEYWORDS if kw in last_topic.lower()]
    if matched_topics:
        topic_hint = " ".join(matched_topics[:2])
        return f"{msg} (regarding {topic_hint}: {last_topic})"
    return f"{last_topic} -> {msg}"
