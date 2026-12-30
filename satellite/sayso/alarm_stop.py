from __future__ import annotations

_TRIGGER_WORDS = frozenset(
    {
        "stop",
        "cancel",
        "end",
        "quiet",
        "silence",
        "shut",
        "shush",
        "hush",
        "enough",
        "dismiss",
        "kill",
        "off",
        "timer",
        "timers",
        "alarm",
        "alarms",
    }
)

_ALLOWED_WORDS = _TRIGGER_WORDS | frozenset(
    {
        "koda",
        "coda",
        "dakota",
        "cola",
        "hey",
        "ok",
        "okay",
        "please",
        "now",
        "the",
        "that",
        "thats",
        "this",
        "it",
        "its",
        "my",
        "all",
        "be",
        "in",
        "turn",
        "up",
        "going",
        "running",
        "ringing",
        "beeping",
        "currently",
        "already",
        "right",
        "sound",
        "noise",
    }
)


def _words(text: str) -> list[str]:
    lowered = text.lower()
    stripped = lowered.replace("'", "").replace("\u2019", "")
    cleaned = "".join(c if c.isalnum() or c.isspace() else " " for c in stripped)
    return [piece for piece in cleaned.split() if piece]


def ringing_timer_name_words(state) -> frozenset[str]:
    timers = getattr(state, "timers", None)
    if timers is None:
        return frozenset()
    ringing_ids = timers.ringing_timers()
    timer_map = getattr(timers, "timers", None)
    if timer_map is None:
        return frozenset()
    extras: set[str] = set()
    for timer_id in ringing_ids:
        entry = timer_map.get(timer_id)
        if entry is None:
            continue
        name = getattr(entry, "name", "") or ""
        extras.update(_words(name))
    return frozenset(extras)


def is_alarm_stop(text: str, timer_name_words: frozenset[str] | set[str] | None = None) -> bool:
    allowed = _ALLOWED_WORDS
    if timer_name_words:
        allowed = allowed | frozenset(timer_name_words)
    tokens = _words(text)
    if not tokens:
        return False
    if not any(token in _TRIGGER_WORDS for token in tokens):
        return False
    return all(token in allowed for token in tokens)
