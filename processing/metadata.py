"""Facts read from the text itself: document code, version and effective date.
They let the index tell the current policy from an old copy of it."""
from __future__ import annotations

import re
from datetime import date, datetime

# The version must follow the code closely. A code alone may only be a mention of another document.
CONTROL = re.compile(
    r"\b([A-Z]{2,6}(?:-[A-Z]{2,6})+-\d{2,5})\b(?s:.{0,120}?)\b[Vv]ersion\s*:?\s*v?(\d+(?:\.\d+)*)"
)
EFFECTIVE = re.compile(r"\beffective(?:\s+(?:from|date))?\s*:?\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4}|\d{4}-\d{2}-\d{2})", re.I)


def parse(text: str) -> dict:
    head = text[:1500]  # document control sits at the top
    control, effective = CONTROL.search(head), EFFECTIVE.search(head)
    return {
        "code": control.group(1) if control else None,
        "version": control.group(2) if control else None,
        "effective": _date(effective.group(1)) if effective else None,
    }


def _date(value: str) -> str | None:
    for fmt in ("%Y-%m-%d", "%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def version_key(version: str | None) -> tuple[int, ...]:
    return tuple(int(x) for x in version.split(".")) if version else ()


def in_force(effective: str | None, today: date | None = None) -> bool:
    return not effective or effective <= (today or date.today()).isoformat()
