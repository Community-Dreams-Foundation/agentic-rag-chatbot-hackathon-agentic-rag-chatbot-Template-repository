from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass
class MemoryWrite:
    target: str
    summary: str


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
    stamp = date.today().isoformat()
    line = f"- [{stamp}] {summary}"
    return _append_unique_line(path, line)


def write_company_memory(summary: str, path: Path) -> bool:
    stamp = date.today().isoformat()
    line = f"- [{stamp}] {summary}"
    return _append_unique_line(path, line)

