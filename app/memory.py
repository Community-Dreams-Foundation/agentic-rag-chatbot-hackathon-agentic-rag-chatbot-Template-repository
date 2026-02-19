from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import os
from pathlib import Path
import re


@dataclass
class MemoryWrite:
    target: str
    summary: str


@dataclass
class MemoryDecision:
    should_write: bool
    target: str
    summary: str
    confidence: float
    reason: str


def _normalize_target(target: str) -> str:
    value = target.strip().upper()
    return value if value in {"USER", "COMPANY"} else ""


def _contains_sensitive_content(text: str) -> bool:
    lowered = text.lower()
    keyword_hits = ("password", "api key", "secret", "private key", "access token", "ssn")
    if any(k in lowered for k in keyword_hits):
        return True

    email_pattern = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    phone_pattern = re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){2}\d{4}\b")
    ssn_pattern = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    return bool(email_pattern.search(text) or phone_pattern.search(text) or ssn_pattern.search(text))


def decide_memory_write(summary: str, target: str) -> MemoryDecision:
    clean = " ".join(summary.strip().split())
    clean_target = _normalize_target(target)
    if not clean_target:
        return MemoryDecision(False, target, clean, 0.0, "invalid_target")
    if len(clean) < 12:
        return MemoryDecision(False, clean_target, clean, 0.2, "too_short")
    if _contains_sensitive_content(clean):
        return MemoryDecision(False, clean_target, clean, 0.0, "sensitive_content")

    user_keywords = ("prefer", "preference", "works as", "role", "analyst", "schedule", "weekly")
    company_keywords = ("bottleneck", "workflow", "limitation", "process", "policy", "recurring")

    confidence = 0.35
    if 20 <= len(clean) <= 180:
        confidence += 0.2

    if clean_target == "USER" and any(k in clean.lower() for k in user_keywords):
        confidence += 0.35
    if clean_target == "COMPANY" and any(k in clean.lower() for k in company_keywords):
        confidence += 0.35

    confidence = min(confidence, 1.0)
    try:
        min_conf = float(os.getenv("MEMORY_MIN_CONFIDENCE", "0.6"))
    except ValueError:
        min_conf = 0.6

    should_write = confidence >= min_conf
    reason = "high_signal" if should_write else "low_signal"
    return MemoryDecision(should_write, clean_target, clean, confidence, reason)


def _append_unique_line(path: Path, line: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("", encoding="utf-8")

    existing = path.read_text(encoding="utf-8").lower()
    if line.lower() in existing:
        return False

    with path.open("a", encoding="utf-8") as f:
        f.write(f"{line}\n")
    return True


def write_user_memory(summary: str, path: Path) -> bool:
    decision = decide_memory_write(summary, "USER")
    if not decision.should_write:
        return False
    stamp = date.today().isoformat()
    line = f"- [{stamp}] {decision.summary}"
    return _append_unique_line(path, line)


def write_company_memory(summary: str, path: Path) -> bool:
    decision = decide_memory_write(summary, "COMPANY")
    if not decision.should_write:
        return False
    stamp = date.today().isoformat()
    line = f"- [{stamp}] {decision.summary}"
    return _append_unique_line(path, line)


def read_memory_entries(path: Path) -> list[str]:
    if not path.exists():
        return []
    entries: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            entries.append(stripped)
    return entries
