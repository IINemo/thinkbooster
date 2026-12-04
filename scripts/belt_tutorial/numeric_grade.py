"""Grade Minerva Math numbers with a 1% relative tolerance.

ThinkBooster's exact-match grader (Qwen2.5-Math's) wants four matching decimals:
it rejects 48.3 for 48, and its absolute tolerance accepts 1e-6 for 1e-8. Minerva
golds are rounded physics results, so numbers are compared relatively here.
Anything that is not a plain number keeps the exact-match verdict.
"""

import re

TOLERANCE = 0.01


NUMBER = (
    r"([+-]?(?:\d+\.?\d*|\.\d+))\s*"
    r"(?:(?:\\(?:times|cdot)|x|×)\s*10\^?\s*([+-]?\d+)|[eE]([+-]?\d+))?"
)


def number(text, unit=False):
    """Value of a plain number such as 20.4, 3.3e12 or 3.28 \\times 10^{12}, or None.

    With ``unit`` a trailing unit and words like "approximately" are ignored:
    final answers read "4.49 cm" or "approximately 1,538 years".
    """
    for junk in ("\\,", "\\!", ",", "{", "}", "$", "~"):
        text = text.replace(junk, "")
    text = text.strip()
    if unit:
        text = re.sub(r"^(?:\\?approx(?:imately)?|about|roughly|\\sim)\s*", "", text, flags=re.I)
        text = re.sub(r"^[A-Za-z]\w*(?:\([^)]*\))?\s*=\s*", "", text)
        m = re.match(NUMBER, text)
        rest = text[m.end() :] if m else ""
        # A unit has letters and may carry exponents (m^-2), but no other number.
        if re.match(r"\s*(?:\\(?:text|mathrm|rm|AA|circ|%)|[A-Za-z%°])", rest) and not re.search(
            r"(?:^|\s)\d|[+=]|\\(?:pi|sqrt|frac|sin|cos|tan|ln|log|exp)|^\s*(?:pi|sqrt)", rest
        ):
            text = text[: m.end()].strip()
    m = re.fullmatch(NUMBER, text)
    if m:
        return float(m[1]) * 10.0 ** int(m[2] or m[3] or 0)
    m = re.fullmatch(r"([+-]?)10\^([+-]?\d+)", text)
    return (-1 if m[1] == "-" else 1) * 10.0 ** int(m[2]) if m else None


def minerva_correct(answer, gold, exact):
    """``exact`` (the exact-match verdict) unless both sides are plain numbers."""
    a, g = number(str(answer), unit=True), number(str(gold))
    if a is None or g is None:
        rhs = re.sub(r"^[A-Za-z]\w*(?:\([^)]*\))?\s*=\s*", "", str(answer).strip())
        return bool(exact) or "".join(rhs.split()) == "".join(str(gold).split())
    return abs(a - g) <= TOLERANCE * abs(g) if g else abs(a) < 1e-9
