"""Frozen follow-up Task4 strict-prefix parser, including whitespace and multiple-tag rules."""
import re
TAG = re.compile(r"\[[a-z]{3}(?:_[a-z]{3})?\]")
def historical(text, known):
    tags = TAG.findall(text)
    predicted = tags[0][1:-1] if tags else None
    if not tags:
        status = "malformed" if "[" in text or "]" in text else "missing"
    elif len(tags) > 1:
        status = "multiple_first_used"
    elif predicted not in known:
        status = "unknown_language"
    else:
        status = "single"
    return predicted, status, tags

def strict(text, known):
    stripped = text.lstrip()
    tags = list(TAG.finditer(stripped))
    remainder = TAG.sub("", stripped)
    other_brackets = "[" in remainder or "]" in remainder
    if not tags:
        return None, "malformed" if other_brackets else "missing", other_brackets
    if len(tags) > 1:
        return None, "multiple", other_brackets
    label = tags[0].group()[1:-1]
    if label not in known:
        return None, "unknown", other_brackets
    if tags[0].start() != 0:
        return None, "misplaced", other_brackets
    return label, "valid", other_brackets

def parser_checks():
    known = {"ces", "cmn"}
    cases = [
        ("[ces] text", "ces", "valid"),
        (" \t[ces]text", "ces", "valid"),
        ("[cmn]", "cmn", "valid"),
        ("text", None, "missing"),
        ("[ce", None, "malformed"),
        ("[zzz] text", None, "unknown"),
        ("[ces] [cmn]", None, "multiple"),
        ("text [ces]", None, "misplaced"),
        ("[broken [ces]", None, "misplaced"),
    ]
    for text, expected, status in cases:
        got = strict(text, known)
        assert got[:2] == (expected, status)
    assert strict("[ces] body [ordinary]", known) == ("ces", "valid", True)
    assert historical("[ces] [cmn]", known)[0] == "ces"
    return len(cases) + 2
