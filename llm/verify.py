"""Check that every number in a reply came from a tool or the owner.

Money is compared after the same formatting as `llm.answer.money`. A mismatch
gets one regeneration; if that still fails, the reply becomes the fallback
text and the cards carry the figures.
"""
from __future__ import annotations

import re
from typing import Callable, Iterable

from .answer import money

FALLBACK = "Here's what I found:"

MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
WORD_NUMBERS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
}

# Order matters: money and percents before bare numbers.
TOKEN_RE = re.compile(
    r"""
    (?P<money>
        -?\$\s*\d{1,3}(?:,\d{3})+(?:\.\d+)?
      | -?\$\s*\d+(?:\.\d+)?\s*[KkMm]
      | -?\$\s*\d+(?:\.\d+)?
      | -?\d+(?:\.\d+)?\s*[Kk]\b
      | -?\d+\.\d+\s*[Mm]\b
    )
    | (?P<percent>-?\d+(?:\.\d+)?\s*%)
    | (?P<month>
        \b(?:January|February|March|April|May|June|July|August|September|October|November|December
           |Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\b
        (?:\s+\d{4})?
      | \b\d{4}-(?:0[1-9]|1[0-2])\b
    )
    | (?P<count>\b\d+(?:\.\d+)?\b)
    """,
    re.VERBOSE | re.IGNORECASE,
)


def _money_value(token: str) -> float | None:
    raw = token.strip().replace(",", "").replace(" ", "")
    sign = -1 if raw.startswith("-") else 1
    raw = raw.lstrip("-").lstrip("$")
    mult = 1.0
    if raw[-1:] in "Kk":
        mult = 1_000
        raw = raw[:-1]
    elif raw[-1:] in "Mm":
        mult = 1_000_000
        raw = raw[:-1]
    try:
        return sign * float(raw) * mult
    except ValueError:
        return None


def normalize(token: str, kind: str) -> str:
    text = token.strip()
    if kind == "money":
        value = _money_value(text)
        return money(value) if value is not None else text
    if kind == "percent":
        number = text.replace("%", "").strip()
        try:
            value = float(number)
        except ValueError:
            return text
        rendered = f"{value:.1f}".rstrip("0").rstrip(".")
        return f"{rendered}%"
    if kind == "month":
        parts = text.replace(",", " ").split()
        name = parts[0].lower()
        month = MONTHS.get(name)
        year = None
        if month is None and re.fullmatch(r"\d{4}-\d{2}", text):
            year, month = int(text[:4]), int(text[5:7])
        elif len(parts) == 2 and parts[1].isdigit():
            year = int(parts[1])
        if month is None:
            return text
        label = MONTH_NAMES[month - 1]
        return f"{label} {year}" if year else label
    if kind == "count":
        try:
            value = float(text)
        except ValueError:
            return text
        if value == int(value):
            return str(int(value))
        return str(value)
    return text


def extract(text: str) -> list[tuple[str, str, str]]:
    """Return (raw, kind, normalized) for every number-like token."""
    found = []
    for match in TOKEN_RE.finditer(text or ""):
        kind = match.lastgroup
        raw = match.group(0)
        found.append((raw, kind, normalize(raw, kind)))
    return found


def _add_number(allowed: set[str], value) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        allowed.add(normalize(str(value), "count"))
        allowed.add(money(float(value)))
        allowed.add(normalize(f"{float(value):.1f}%", "percent"))
        # A fraction such as 0.05 is also 5%.
        if 0 < abs(float(value)) <= 1:
            allowed.add(normalize(f"{float(value) * 100:.1f}%", "percent"))
        return
    if isinstance(value, str):
        for raw, kind, norm in extract(value):
            allowed.add(norm)
            allowed.add(raw.strip())
        if re.fullmatch(r"\d{4}-\d{2}", value):
            allowed.add(normalize(value, "month"))
            allowed.add(normalize(value, "month").split()[0])
        word = WORD_NUMBERS.get(value.lower())
        if word:
            allowed.add(word)


def allowed_from(tool_results: Iterable[dict], owner_message: str = "") -> set[str]:
    allowed: set[str] = set()

    def walk(obj) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in ("horizon",) and isinstance(value, str) and value.endswith("m") and value[:-1].isdigit():
                    allowed.add(value[:-1])
                walk(value)
            return
        if isinstance(obj, list):
            for item in obj:
                walk(item)
            return
        _add_number(allowed, obj)

    for result in tool_results:
        walk(result)
    for raw, kind, norm in extract(owner_message):
        allowed.add(norm)
        allowed.add(raw.strip())
    for word, digit in WORD_NUMBERS.items():
        if re.search(rf"\b{word}\b", owner_message or "", re.I):
            allowed.add(digit)
    # Month names in the owner message are allowed even without a year.
    for raw, kind, norm in extract(owner_message):
        if kind == "month":
            allowed.add(norm.split()[0])
    return allowed


def mismatches(text: str, tool_results: Iterable[dict], owner_message: str = "") -> list[str]:
    allowed = allowed_from(tool_results, owner_message)
    bad = []
    for raw, kind, norm in extract(text):
        candidates = {norm, raw.strip()}
        if kind == "month":
            candidates.add(norm.split()[0])
        if kind == "money":
            value = _money_value(raw)
            if value is not None:
                candidates.add(normalize(str(value), "count"))
                candidates.add(money(value))
        if candidates.isdisjoint(allowed):
            bad.append(raw.strip())
    return bad


def check_reply(
    text: str,
    tool_results: list[dict],
    owner_message: str = "",
    regenerate: Callable[[list[str]], str] | None = None,
) -> str:
    """Return a reply whose numbers all check out, or the fallback text."""
    bad = mismatches(text, tool_results, owner_message)
    if not bad:
        return text
    if regenerate is None:
        return FALLBACK
    rewritten = (regenerate(bad) or "").strip()
    if rewritten and not mismatches(rewritten, tool_results, owner_message):
        return rewritten
    return FALLBACK


def clean_suggestions(suggestions: list[str] | None) -> list[str]:
    out = []
    for item in suggestions or []:
        text = (item or "").strip()
        if text and not any(kind != "month" for _, kind, _ in extract(text)):
            out.append(text)
        if len(out) == 3:
            break
    return out
