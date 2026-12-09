"""Small text helpers shared by the engine, layout and training code."""

from __future__ import annotations

import re


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def has_cyrillic(text: str) -> bool:
    return any("Ѐ" <= c <= "ӿ" for c in text)


def is_cyrillic_token(tok: str) -> bool:
    letters = [c for c in tok if c.isalpha()]
    return bool(letters) and all("Ѐ" <= c <= "ӿ" for c in letters)


def detect_language(text: str) -> str:
    """Very small heuristic: ``ru`` when Cyrillic letters dominate, else ``en``."""
    cyr = sum(1 for c in text if "Ѐ" <= c <= "ӿ")
    lat = sum(1 for c in text if ("a" <= c.lower() <= "z"))
    return "ru" if cyr >= lat and cyr > 0 else "en"


_RU_VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
_RU_NO_START = set("ьъйЬЪЙ")
_EN_VOWELS = set("aeiouyAEIOUY")
# Consonant pairs that form one sound or a common onset cluster and must not be split.
_EN_KEEP_TOGETHER = {
    "bl", "br", "ch", "ck", "cl", "cr", "dr", "fl", "fr", "gh", "gl", "gr", "kn", "ng", "ph", "pl", "pr",
    "qu", "sc", "sh", "sk", "sl", "sm", "sn", "sp", "st", "sw", "th", "tr", "tw", "wh", "wr",
}
_EN_BAD_TAIL_STARTS = ("x",)
_EN_SUFFIX_NO_BREAK = {"ed", "es", "ly", "er", "le"}


def hyphenate_ru_splits(word: str) -> list[tuple[str, str]]:
    """Valid Russian syllable splits ``(left_with_hyphen, right)``, best candidates first.

    Rules: both halves keep a vowel, the carried part never starts with ``ь/ъ/й``
    or with ``consonant + ь/ъ``, doubled consonants are split between the pair,
    and carried tails shorter than three letters are discouraged.
    """
    m = re.match(r"^([«(\"']*)([А-Яа-яЁё]+)([»)\"'.,:;!?]*)$", word)
    if not m:
        return []
    lead, core, trail = m.groups()
    if len(core) < 6:
        return []
    n = len(core)
    if sum(1 for ch in core if ch in _RU_VOWELS) < 2:
        return []
    splits: list[tuple[str, str, float]] = []
    for k in range(n - 2, 1, -1):
        left, right = core[:k], core[k:]
        if not any(c in _RU_VOWELS for c in left) or not any(c in _RU_VOWELS for c in right):
            continue
        if right[0] in _RU_NO_START:
            continue
        if len(right) >= 2 and right[1] in _RU_NO_START:
            continue
        if len(right) >= 2 and right[0].lower() == right[1].lower() and right[0] not in _RU_VOWELS:
            continue
        ok = (
            (left[-1] in _RU_VOWELS)
            or (left[-1] in _RU_NO_START)
            or (left[-1] not in _RU_VOWELS and right[0] not in _RU_VOWELS)
        )
        if ok:
            is_dbl_split = left[-1].lower() == right[0].lower() and left[-1] not in _RU_VOWELS
            pen_v = -0.5 if is_dbl_split else (0 if left[-1] in _RU_VOWELS else 1)
            pen_short = 4 if len(right) < 3 else 0
            splits.append((f"{lead}{left}-", f"{right}{trail}", pen_v + pen_short))
    splits.sort(key=lambda item: (-len(item[0]) + item[2] * 1.4))
    return [(l_h, r_h) for l_h, r_h, _ in splits]


def hyphenate_en_splits(word: str) -> list[tuple[str, str]]:
    """Conservative English splits (vowel-consonant boundaries, >= 3 letters each side)."""
    m = re.match(r"^([\"'(]*)([A-Za-z]+)([\"').,:;!?]*)$", word)
    if not m:
        return []
    lead, core, trail = m.groups()
    if len(core) < 7:
        return []
    splits: list[tuple[str, str, float]] = []
    low = core.lower()
    for k in range(len(core) - 3, 2, -1):
        left, right = core[:k], core[k:]
        if not any(c in _EN_VOWELS for c in left) or not any(c in _EN_VOWELS for c in right):
            continue
        if low[k - 1 : k + 1] in _EN_KEEP_TOGETHER or low[k:].startswith(_EN_BAD_TAIL_STARTS) or low[k:] in _EN_SUFFIX_NO_BREAK:
            continue
        if len(right) >= 2 and right[0] not in _EN_VOWELS and right[1] not in _EN_VOWELS and low[k : k + 2] not in _EN_KEEP_TOGETHER:
            continue
        a, b = left[-1], right[0]
        if a in _EN_VOWELS and b not in _EN_VOWELS:
            pen = 0.5
        elif a not in _EN_VOWELS and b not in _EN_VOWELS and a.lower() == b.lower():
            pen = -0.5
        elif a not in _EN_VOWELS and b not in _EN_VOWELS:
            pen = 0.8
        else:
            continue
        splits.append((f"{lead}{left}-", f"{right}{trail}", pen))
    splits.sort(key=lambda item: (-len(item[0]) + item[2] * 1.4))
    return [(l_h, r_h) for l_h, r_h, _ in splits]


def hyphenate_splits(word: str) -> list[tuple[str, str]]:
    """Language-aware hyphenation candidates for a single token."""
    if has_cyrillic(word):
        return hyphenate_ru_splits(word)
    return hyphenate_en_splits(word)
