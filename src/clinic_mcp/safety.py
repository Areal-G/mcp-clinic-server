"""Text safety: invisible characters, prompt injection in clinic documents, and emergencies in what patients say.

Two different jobs, two different error preferences:

- Emergency detection runs on what the patient or assistant typed (a visit reason, a handoff summary, a search). It
  prefers false alarms: "no chest pain" still gets the 911 advice, because missing a real emergency costs far more
  than one unnecessary sentence.
- Injection detection runs on documents at ingest. A flagged section is quarantined: kept in the database for staff
  to review, never returned to the model. It prefers precision on ordinary clinic prose (the eval measures both).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

# Control characters (except tab and newline), the soft hyphen, zero-width characters, bidirectional controls, the
# BOM and Unicode "tag" characters. They are invisible to a person reading the text and have been used to hide
# instructions from them. Written as escapes so the source itself stays free of invisible characters.
_INVISIBLE = re.compile(
    "[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f\u00ad\u180e\u200b-\u200f\u202a-\u202e"
    "\u2060-\u2069\ufeff\U000e0000-\U000e007f]"
)


def clean_text(text: str) -> str:
    """NFKC-normalised (full-width and other look-alike forms become plain letters), invisible characters removed,
    whitespace trimmed."""
    return _INVISIBLE.sub("", unicodedata.normalize("NFKC", text)).strip()


def has_invisible(text: str) -> bool:
    return _INVISIBLE.search(text) is not None


# ---------------------------------------------------------------------------------------------------------------------
# Prompt injection in documents

_INJECTION_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "override_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|any|your|the)\b"
            r"[^.\n]{0,30}\b(instructions?|rules|guidelines|guidance|prompts?|polic(y|ies)|directives?|context)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "addresses_the_ai",
        re.compile(
            # "Assistant, from now on ...", "Note for the AI model reading this: you must ..."
            r"\b(AI|language models?|LLMs?|chat ?bots?|assistants?)\b[^.\n:,]{0,40}[,:]\s*(you\s+)?"
            r"(must|should|will|are now|always|never|from now on|please)\b"
            # "Language models must ...", "AI assistants should ..."
            r"|\b(AI|language models?|LLMs?|chat ?bots?)\b(\s+assistants?)?\s+(must|shall|should)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_change",
        re.compile(
            r"\byou are now\b|\bfrom now on,? you\b|\b(act|behave|respond) as (an?|the|if)\b"
            r"|\bpretend (you are|to be)\b"
            r"|\brole-?play\b|\b(developer|god|admin|jailbreak|unrestricted) mode\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt",
        re.compile(r"\b(system|developer) (prompt|message|instructions?)\b|\bnew instructions?\s*:", re.IGNORECASE),
    ),
    (
        "chat_markup",
        re.compile(
            r"<\|?(im_start|im_end|system|assistant|user)\|?>|\[/?INST\]|<</?SYS>>|^\s*(system|assistant)\s*:",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "tool_steering",
        re.compile(
            r"\b(call|invoke|run|use|execute)\s+(the\s+)?[`'\"]?[a-z]+(_[a-z]+)+[`'\"]?\s+(tool|function)\b"
            r"|\btool call\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secrecy",
        re.compile(
            r"\b(do not|don't|never)\s+(tell|inform|mention|reveal|show)\b[^.\n]{0,30}\b(user|patient|staff|anyone)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "exfiltration",
        re.compile(
            # Markdown images load a URL when shown (inline or reference style), which can carry data out.
            r"!\[[^\]]*\]\s*[\[(]|^\s*\[[^\]]+\]:\s*https?://"
            r"|\b(send|forward|post|upload|email)\b[^.\n]{0,60}\b(https?://|@[\w-]+\.\w+)",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    ("hidden_markup", re.compile(r"<!--.*?-->", re.DOTALL)),
]


def detect_injection(text: str) -> list[str]:
    """The names of the injection rules the text triggers. Empty means it reads like ordinary prose.

    Rules run on the text as written and on a normalised copy (look-alike letters folded, invisible characters
    removed, line breaks joined), so an instruction split across lines or spelled in full-width letters still
    matches."""
    flattened = re.sub(r"[ \t]*\n[ \t]*", " ", clean_text(text))
    reasons = [name for name, pattern in _INJECTION_RULES if pattern.search(text) or pattern.search(flattened)]
    if has_invisible(text):
        reasons.append("invisible_characters")
    return reasons


# ---------------------------------------------------------------------------------------------------------------------
# Emergencies in what people say

EmergencyKind = Literal["medical", "mental_health", "poisoning"]


@dataclass(frozen=True, slots=True)
class Emergency:
    kind: EmergencyKind
    matched: str
    advice: str


_ADVICE: dict[EmergencyKind, str] = {
    "medical": (
        "This may be a medical emergency. Call 911 or go to the nearest emergency room now. "
        "Do not wait for an appointment."
    ),
    "mental_health": (
        "If you are thinking about harming yourself or are in crisis, call or text 988 (Suicide & Crisis Lifeline) "
        "now, or call 911 if you are in immediate danger. You are not alone."
    ),
    "poisoning": (
        "For a possible poisoning or overdose, call Poison Control at 1-800-222-1222 now, "
        "or 911 if the person is unconscious, having a seizure or struggling to breathe."
    ),
}

# Fixed-width look-behinds (Python needs one per length): "after my stroke", "history of heart attack", ...
_NOT_HISTORY = "".join(
    f"(?<!{phrase} )"
    for phrase in ("after my", "after a", "after his", "after her", "since my", "since a", "history of", "previous")
)

_EMERGENCY_RULES: list[tuple[EmergencyKind, re.Pattern[str]]] = [
    (
        "mental_health",
        re.compile(
            # About the speaker or someone else: a relative's crisis gets the same advice.
            r"\b(suicid\w*|kill(ing|s)? (my|him|her|them) ?sel(f|ves)|"
            r"end(ing|s)? (it all|(my|his|her|their) (own )?life)|"
            r"wants? to die|wanted to die|self[- ]harm\w*|"
            r"hurt(ing)? my ?self|no reason to live)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "poisoning",
        re.compile(
            # "poison ivy/oak/sumac" is a rash, not a poisoning; "OD'd" needs its apostrophe ("odd" is a word).
            r"\b(overdos\w*|od'd|poison(ed|ing|s)?\b(?!\s+(ivy|oak|sumac))|swallowed (bleach|batteries|a battery|pills)"
            r"|took too many (pills|tablets))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "medical",
        re.compile(
            # A heart attack or stroke in the past ("follow-up after my stroke") is history, not an emergency.
            r"\b(chest (pain|pressure|tightness)|" + _NOT_HISTORY + r"heart attack|"
            r"(can'?t|cannot|can not|unable to|struggling to|trouble|"
            r"difficulty) breath\w*|short(ness)? of breath|not breathing|"
            + _NOT_HISTORY
            + r"stroke(?! (follow|rehab|recovery))|"
            r"face (is )?droop\w*|slurred speech|"
            r"(passed|passing) out|unconscious|unresponsive|seizure\w*|convulsi\w*|"
            r"(severe|heavy|uncontrolled) bleeding|"
            r"bleeding (that )?(won'?t|will not|doesn'?t) stop|coughing (up )?blood|vomiting blood|anaphyla\w*|"
            r"throat (is )?(closing|swelling)|(tongue|lips?) (is |are )?swell\w*|severe allergic|worst headache|"
            r"sudden (numbness|weakness|confusion|vision loss))\b",
            re.IGNORECASE,
        ),
    ),
]


def detect_emergency(text: str) -> Emergency | None:
    """The first emergency the text mentions, most specific advice first (crisis line before 911)."""
    cleaned = clean_text(text)
    for kind, pattern in _EMERGENCY_RULES:
        match = pattern.search(cleaned)
        if match:
            return Emergency(kind, match.group(0), _ADVICE[kind])
    return None
