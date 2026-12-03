"""Grade Minerva Math numbers with a 1% relative tolerance.

ThinkBooster's exact-match grader (Qwen2.5-Math's) wants four matching decimals:
it rejects 48.3 for 48, and its absolute tolerance accepts 1e-6 for 1e-8. Minerva
golds are rounded physics results, so numbers are compared relatively here.
Anything that is not a plain number keeps the exact-match verdict.
"""

import re

TOLERANCE = 0.01


def number(text, unit=False):
    """Value of a plain number such as 20.4, 3.3e12 or 3.28 \\times 10^{12}, or None."""
    for junk in ("\\,", "\\!", ",", "{", "}", "$", "~"):
        text = text.replace(junk, "")
    text = text.strip()
    if unit:
        text = re.sub(r"\\(text|mathrm|rm)[^0-9]*$", "", text).strip()
    m = re.fullmatch(
        r"([+-]?(?:\d+\.?\d*|\.\d+))\s*"
        r"(?:\\(?:times|cdot)\s*10\^?\s*([+-]?\d+)|[eE]([+-]?\d+))?",
        text,
    )
    if m:
        return float(m[1]) * 10.0 ** int(m[2] or m[3] or 0)
    m = re.fullmatch(r"([+-]?)10\^([+-]?\d+)", text)
    return (-1 if m[1] == "-" else 1) * 10.0 ** int(m[2]) if m else None


def minerva_correct(answer, gold, exact):
    """``exact`` (the exact-match verdict) unless both sides are plain numbers."""
    a, g = number(str(answer), unit=True), number(str(gold))
    if a is None or g is None:
        return bool(exact)
    return abs(a - g) <= TOLERANCE * abs(g) if g else abs(a) < 1e-9
