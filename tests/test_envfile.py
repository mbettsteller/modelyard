"""Tests for the comment-preserving ``.env`` reader/writer."""

from __future__ import annotations

from pathlib import Path

import pytest

from modelctl import envfile


def test_parse_handles_quotes_comments_and_export() -> None:
    text = """
# a comment
   # indented comment
PLAIN=value
DOUBLE="with spaces"
SINGLE='single'
export EXPORTED=yes
EMPTY=
SPACED = padded
not an assignment
"""
    assert envfile.parse(text) == {
        "PLAIN": "value",
        "DOUBLE": "with spaces",
        "SINGLE": "single",
        "EXPORTED": "yes",
        "EMPTY": "",
        "SPACED": "padded",
    }


def test_parse_keeps_equals_and_hash_inside_values() -> None:
    parsed = envfile.parse("ARGS=--foo=bar --baz=1\nQUOTED='a#b'\nMISMATCHED=\"x'\n")
    assert parsed == {"ARGS": "--foo=bar --baz=1", "QUOTED": "a#b", "MISMATCHED": "\"x'"}


def test_parse_later_duplicate_wins() -> None:
    assert envfile.parse("KEY=first\nKEY=second\n") == {"KEY": "second"}


def test_parse_strips_inline_comment_like_compose() -> None:
    assert envfile.parse("CTX_SIZE=65536  # 64K\n") == {"CTX_SIZE": "65536"}


def test_read_missing_file_is_empty(tmp_path: Path) -> None:
    assert envfile.read(tmp_path / "nope.env") == {}


def test_update_keeps_comments_order_and_unrelated_keys(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("# header\nA=1\n\n# about B\nB=2\nC=3\n", encoding="utf-8")
    envfile.update(env, {"B": "20"})
    assert env.read_text(encoding="utf-8") == "# header\nA=1\n\n# about B\nB=20\nC=3\n"


def test_update_appends_new_keys_in_order(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("A=1\n", encoding="utf-8")
    envfile.update(env, {"Z": "26", "A": "10", "M": "13"})
    assert env.read_text(encoding="utf-8") == "A=10\nZ=26\nM=13\n"


def test_update_rewrites_export_line_without_prefix(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("export A=1\n", encoding="utf-8")
    envfile.update(env, {"A": "2"})
    assert envfile.read(env) == {"A": "2"}


def test_update_drops_stale_duplicates(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("A=old\nB=keep\nA=older\nB=dup\n", encoding="utf-8")
    envfile.update(env, {"A": "new"})
    # Only the updated key is deduplicated; untouched duplicates stay as written.
    assert env.read_text(encoding="utf-8") == "A=new\nB=keep\nB=dup\n"


def test_update_seeds_from_template(tmp_path: Path) -> None:
    template = tmp_path / ".env.example"
    template.write_text("# example\nPORT=8081\nMODEL=\n", encoding="utf-8")
    env = tmp_path / ".env"
    envfile.update(env, {"MODEL": "x"}, template=template)
    assert env.read_text(encoding="utf-8") == "# example\nPORT=8081\nMODEL=x\n"
    assert template.read_text(encoding="utf-8") == "# example\nPORT=8081\nMODEL=\n"


def test_update_existing_file_ignores_template(tmp_path: Path) -> None:
    template = tmp_path / ".env.example"
    template.write_text("FROM_TEMPLATE=1\n", encoding="utf-8")
    env = tmp_path / ".env"
    env.write_text("OWN=1\n", encoding="utf-8")
    envfile.update(env, {"X": "y"}, template=template)
    assert envfile.read(env) == {"OWN": "1", "X": "y"}


def test_update_without_file_or_template_creates_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    envfile.update(env, {"A": "1"}, template=tmp_path / "missing")
    assert env.read_text(encoding="utf-8") == "A=1\n"


@pytest.mark.parametrize("value", ["--chat-template x#y", " padded "])
def test_update_quotes_values_that_would_not_round_trip(tmp_path: Path, value: str) -> None:
    env = tmp_path / ".env"
    envfile.update(env, {"V": value})
    assert env.read_text(encoding="utf-8").startswith("V='")
    assert envfile.read(env) == {"V": value}


def test_update_writes_plain_values_unquoted(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    envfile.update(env, {"ARGS": "--jinja --foo=bar"})
    assert env.read_text(encoding="utf-8") == "ARGS=--jinja --foo=bar\n"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ('A="/data/x"  # big disk', "/data/x"),
        ("A='v # not a comment' # comment", "v # not a comment"),
        ("A=plain # comment", "plain"),
        ("A=a#b", "a#b"),
    ],
)
def test_parse_inline_comments_like_dotenv(line, expected):
    assert envfile.parse(line) == {"A": expected}


@pytest.mark.parametrize("value", ["it's #1", "'x'", '"x"', " lead", "a # b"])
def test_tricky_values_round_trip(tmp_path, value):
    path = tmp_path / ".env"
    envfile.update(path, {"A": value})

    assert envfile.read(path) == {"A": value}


def test_unrepresentable_value_raises(tmp_path):
    with pytest.raises(envfile.EnvFileError):
        envfile.update(tmp_path / ".env", {"A": """it's "#" """})
