"""Answer extraction and canonicalization for verified (2+1) mode.

Only finished answers (`finish_reason == "stop"`) are eligible for voting.
Length-capped or malformed outputs always abstain.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

VALID_COMPARATORS = ("auto", "boxed", "json", "choice", "exact")

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FINAL_LINE_RE = re.compile(r"(?im)^\s*(?:FINAL|ANSWER)\s*:\s*(.+?)\s*$")
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_CHOICE_RE = re.compile(
    r"^\s*(?:answer\s*[:\-]\s*)?\(?([A-J]|YES|NO|TRUE|FALSE)\)?\.?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedAnswer:
    """Canonical comparable key extracted from a single completion."""

    canonical: str | None
    kind: str  # "boxed" | "json" | "choice" | "exact" | "prose" | "unfinished" | "unparseable"
    raw_value: str | None = None


def strip_visible_content(content: str | None) -> str:
    """Strip inline `<think>...</think>` blocks if a backend did not separate them."""
    if not content:
        return ""
    if "</think>" in content.lower():
        cleaned = _THINK_BLOCK_RE.sub("", content)
        # Handle unclosed leading think or trailing </think> prefix
        idx = cleaned.lower().rfind("</think>")
        if idx != -1:
            cleaned = cleaned[idx + len("</think>") :]
        return cleaned.strip()
    if "<think>" in content.lower():
        # Still inside an unclosed think block -> no visible final answer
        return ""
    return content.strip()


def _extract_last_boxed(text: str) -> str | None:
    """Extract the last balanced `\\boxed{...}` expression from text."""
    marker = r"\boxed{"
    pos = text.rfind(marker)
    if pos == -1:
        return None
    i = pos + len(marker)
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    if depth != 0:
        return None
    val = "".join(out).strip()
    return val if val else None


def _normalize_scalar(value: str) -> str:
    """Normalize whitespace, thousands commas in plain integers, and trailing punctuation."""
    s = " ".join(value.strip().split())
    s = s.strip("$").strip()
    # Canonicalize plain signed/unsigned integers (e.g. "1,234" or "0042" -> "1234", "42")
    compact = s.replace(",", "")
    if re.fullmatch(r"[+-]?[0-9]+", compact):
        try:
            return str(int(compact))
        except ValueError:
            pass
    return s


def _extract_boxed_or_final(text: str) -> ExtractedAnswer | None:
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return ExtractedAnswer(canonical=_normalize_scalar(boxed), kind="boxed", raw_value=boxed)
    matches = _FINAL_LINE_RE.findall(text)
    if matches:
        raw = matches[-1].strip()
        choice = _CHOICE_RE.match(raw)
        if choice:
            return ExtractedAnswer(canonical=choice.group(1).upper(), kind="choice", raw_value=raw)
        return ExtractedAnswer(canonical=_normalize_scalar(raw), kind="boxed", raw_value=raw)
    return None


def _canonicalize_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _extract_json(text: str) -> ExtractedAnswer | None:
    candidates: list[str] = []
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        candidates.append(stripped)
    for match in reversed(_FENCED_JSON_RE.findall(text)):
        candidates.append(match.strip())
    for cand in candidates:
        if not cand or not cand.startswith(("{", "[")):
            continue
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, (dict, list)):
            return ExtractedAnswer(
                canonical=_canonicalize_json(parsed),
                kind="json",
                raw_value=cand,
            )
    return None


def _extract_choice(text: str) -> ExtractedAnswer | None:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    # Check last non-empty line first, then full short reply
    for cand in (lines[-1], text.strip()):
        m = _CHOICE_RE.match(cand)
        if m:
            val = m.group(1).upper()
            return ExtractedAnswer(canonical=val, kind="choice", raw_value=cand)
    return None


def _extract_exact(text: str, *, max_len: int = 120) -> ExtractedAnswer | None:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    if len(lines) == 1 and len(lines[0]) <= max_len:
        norm = _normalize_scalar(lines[0])
        if norm:
            return ExtractedAnswer(canonical=norm.lower(), kind="exact", raw_value=lines[0])
    return None


def extract_answer(
    content: str | None,
    finish_reason: str | None,
    comparator: str = "auto",
) -> ExtractedAnswer:
    """Extract a canonical comparable answer from a model completion."""
    if comparator not in VALID_COMPARATORS:
        raise ValueError(
            f"Invalid comparator {comparator!r}; expected one of {', '.join(VALID_COMPARATORS)}"
        )
    if finish_reason != "stop":
        return ExtractedAnswer(canonical=None, kind="unfinished")

    visible = strip_visible_content(content)
    if not visible:
        return ExtractedAnswer(canonical=None, kind="unparseable")

    if comparator == "boxed":
        return _extract_boxed_or_final(visible) or ExtractedAnswer(canonical=None, kind="unparseable")
    if comparator == "json":
        return _extract_json(visible) or ExtractedAnswer(canonical=None, kind="unparseable")
    if comparator == "choice":
        return _extract_choice(visible) or ExtractedAnswer(canonical=None, kind="unparseable")
    if comparator == "exact":
        return _extract_exact(visible, max_len=240) or ExtractedAnswer(
            canonical=None, kind="unparseable"
        )

    # comparator == "auto"
    for fn in (
        _extract_boxed_or_final,
        _extract_json,
        _extract_choice,
        lambda t: _extract_exact(t, max_len=80),
    ):
        found = fn(visible)
        if found is not None:
            return found

    return ExtractedAnswer(canonical=None, kind="prose")
