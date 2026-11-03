"""Minimal, comment-preserving reader/writer for compose-style ``.env`` files."""

from __future__ import annotations

import re
from pathlib import Path


class EnvFileError(ValueError):
    """A value that cannot be represented in a ``.env`` file."""


def _split(line: str) -> tuple[str, str] | None:
    """Return ``(key, value)`` for an assignment line, ``None`` for comments/blanks."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        return None
    key, _, value = stripped.partition("=")
    key = key.removeprefix("export ").strip()
    value = value.strip()
    if quoted := re.match(r"""^(['"])(.*?)\1\s*(?:#.*)?$""", value):
        return key, quoted.group(2)
    # Unquoted: " # ..." starts an inline comment (compose / python-dotenv semantics).
    return key, re.split(r"\s+#", value, maxsplit=1)[0]


def parse(text: str) -> dict[str, str]:
    """Parse ``.env`` text into a dict (later assignments win, like compose)."""
    return dict(kv for kv in map(_split, text.splitlines()) if kv)


def read(path: Path) -> dict[str, str]:
    """Read ``path`` as a ``.env`` file; a missing file reads as empty."""
    return parse(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _format(key: str, value: str) -> str:
    """Render ``key=value`` so that :func:`parse` (and compose) read ``value`` back."""
    needs_quotes = "#" in value or value != value.strip() or (value[:1] in "'\"" and value != "")
    if not needs_quotes:
        return f"{key}={value}"
    for quote in "'\"":
        if quote not in value and "\\" not in value:
            return f"{key}={quote}{value}{quote}"
    raise EnvFileError(f"cannot store {key}={value!r} in .env (mixes quotes with '#' or edge spaces)")


def update(path: Path, updates: dict[str, str], template: Path | None = None) -> None:
    """Set ``updates`` in ``path``, keeping comments, order and unrelated keys.

    A missing ``path`` is seeded from ``template`` (e.g. ``.env.example``).
    Keys not present yet are appended at the end.
    """
    if path.is_file():
        lines = path.read_text(encoding="utf-8").splitlines()
    elif template is not None and template.is_file():
        lines = template.read_text(encoding="utf-8").splitlines()
    else:
        lines = []
    pending = dict(updates)
    out = []
    for line in lines:
        kv = _split(line)
        if kv and kv[0] in pending:
            out.append(_format(kv[0], pending.pop(kv[0])))
        elif not (kv and kv[0] in updates):  # drop stale duplicates of updated keys
            out.append(line)
    out.extend(_format(key, value) for key, value in pending.items())
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
