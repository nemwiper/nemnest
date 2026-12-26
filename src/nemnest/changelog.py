"""The notes of each version, read from CHANGELOG.md next to this file.

The same file is what the window shows after an update, and its section for
a version is the text of that version's release on GitHub (the release
workflow runs `python -m nemnest.changelog vX.Y.Z`), which is in turn what the
window shows when it offers the update.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PATH = Path(__file__).with_name("CHANGELOG.md")
HEADING = re.compile(r"^## +v?(\d+(?:\.\d+)*)(?: *\((.*?)\))? *$")


def _key(version) -> tuple:
    m = re.fullmatch(r"v?(\d+(?:\.\d+)*)", str(version).strip())
    return tuple(int(p) for p in m.group(1).split(".")) if m else ()


def sections(text: str | None = None) -> list:
    """[{'version', 'date', 'notes'}], newest first. Empty if the file is missing."""
    if text is None:
        try:
            text = PATH.read_text(encoding="utf-8")
        except OSError:
            return []
    found, current = [], None
    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            current = {"version": m.group(1), "date": m.group(2) or "", "lines": []}
            found.append(current)
        elif current is not None:
            current["lines"].append(line)
    return [{"version": s["version"], "date": s["date"], "notes": "\n".join(s["lines"]).strip()} for s in found]


def notes(version, text: str | None = None) -> str | None:
    """The notes of one version ('0.3.1' or 'v0.3.1'), or None if it has none."""
    for s in sections(text):
        if _key(s["version"]) == _key(version):
            return s["notes"]
    return None


def since(old, new, text: str | None = None) -> list:
    """The sections after version `old` up to `new`, newest first. With no
    usable `old`, only the section of `new`."""
    lo, hi = _key(old) if old else (), _key(new)
    return [s for s in sections(text)
            if _key(s["version"]) <= hi and (_key(s["version"]) > lo if lo else _key(s["version"]) == hi)]


def upto(version, text: str | None = None) -> list:
    """The sections of `version` and of everything before it, newest first."""
    return [s for s in sections(text) if _key(s["version"]) <= _key(version)]


def as_text(parts: list) -> str:
    """Several sections as one Markdown text, each under its version."""
    return "\n\n".join(f"## {s['version']}\n\n{s['notes']}" for s in parts)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m nemnest.changelog VERSION", file=sys.stderr)
        return 2
    text = notes(argv[0])
    if not text:
        print(f"CHANGELOG.md has no notes for {argv[0]}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
