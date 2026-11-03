"""Tests for model discovery in Ollama stores and GGUF directories."""

from __future__ import annotations

import json
import logging
import struct
from pathlib import Path

import pytest
from conftest import make_gguf, make_ollama_model

from modelctl import models
from modelctl.models import (
    display_stem,
    find_file,
    find_ollama,
    gguf_architecture,
    gguf_parts,
    guess_quant,
    human_size,
    is_gguf,
    iter_files,
    iter_ollama,
)

# --- Ollama store ------------------------------------------------------------


def test_iter_ollama_missing_store_is_empty(tmp_path: Path) -> None:
    assert list(iter_ollama(tmp_path / "nope")) == []


def test_iter_ollama_library_and_third_party_names(tmp_path: Path) -> None:
    store = tmp_path / "ollama"
    blob = make_ollama_model(store, "llama3", "8b", size=128)
    make_ollama_model(store, "Qwen3-GGUF", "Q4_K_M", namespace="unsloth", registry="hf.co")
    found = {m.ref: m for m in iter_ollama(store)}
    assert set(found) == {"llama3:8b", "hf.co/unsloth/Qwen3-GGUF:Q4_K_M"}
    llama = found["llama3:8b"]
    assert llama.model_blob == blob
    assert llama.blob_path == store / "blobs" / blob
    assert llama.size == 128
    assert (llama.params, llama.quant) == ("8B", "Q4_K_M")
    assert llama.projector_blob is None


def test_iter_ollama_user_namespace_on_default_registry(tmp_path: Path) -> None:
    store = tmp_path / "ollama"
    make_ollama_model(store, "mymodel", namespace="someuser")
    assert [m.ref for m in iter_ollama(store)] == ["someuser/mymodel:latest"]


def test_iter_ollama_detects_projector(tmp_path: Path) -> None:
    store = tmp_path / "ollama"
    make_ollama_model(store, "llava", projector=True)
    (model,) = iter_ollama(store)
    assert model.projector_blob is not None
    assert (store / "blobs" / model.projector_blob).is_file()


def test_iter_ollama_skips_unreadable_manifest(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    store = tmp_path / "ollama"
    make_ollama_model(store, "good")
    bad = store / "manifests" / "registry.ollama.ai" / "library" / "broken" / "latest"
    bad.parent.mkdir(parents=True)
    bad.write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger=models.__name__):
        refs = [m.ref for m in iter_ollama(store)]
    assert refs == ["good:latest"]
    assert "broken" in caplog.text


def test_iter_ollama_without_config_blob_reports_unknown(tmp_path: Path) -> None:
    store = tmp_path / "ollama"
    make_ollama_model(store, "plain")
    manifest_path = store / "manifests" / "registry.ollama.ai" / "library" / "plain" / "latest"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["config"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (model,) = iter_ollama(store)
    assert (model.params, model.quant) == ("?", "?")


def test_find_ollama_tag_defaults_to_latest(tmp_path: Path) -> None:
    store = tmp_path / "ollama"
    make_ollama_model(store, "gemma")
    make_ollama_model(store, "gemma", "2b")
    assert find_ollama(store, "gemma").tag == "latest"
    assert find_ollama(store, "gemma:2b").tag == "2b"
    assert find_ollama(store, "gemma:7b") is None
    assert find_ollama(store, "missing") is None


# --- GGUF files ----------------------------------------------------------------


def test_gguf_parts_single_file(tmp_path: Path) -> None:
    single = make_gguf(tmp_path / "m.gguf")
    assert gguf_parts(single) == [single]


def test_gguf_parts_complete_and_incomplete_split(tmp_path: Path) -> None:
    parts = [make_gguf(tmp_path / f"big-{i:05d}-of-00003.gguf") for i in (1, 2, 3)]
    assert gguf_parts(parts[0]) == parts
    parts[1].unlink()
    assert gguf_parts(parts[0]) is None


def test_display_stem() -> None:
    assert display_stem(Path("Qwen3-235B-Q4_K_M-00001-of-00003.gguf")) == "Qwen3-235B-Q4_K_M"
    assert display_stem(Path("model.gguf")) == "model"


@pytest.mark.parametrize(
    ("stem", "quant"),
    [
        ("GLM-4.7-Flash-UD-Q4_K_XL", "UD-Q4_K_XL"),
        ("Meta-Llama-3.1-8B-Instruct-Q8_0", "Q8_0"),
        ("Qwen3-235B-A22B-IQ4_XS", "IQ4_XS"),
        ("gemma-3-27b-it-BF16", "BF16"),
        ("Mistral-7B-Instruct", "?"),
    ],
)
def test_guess_quant(stem: str, quant: str) -> None:
    assert guess_quant(stem) == quant


def test_find_file_with_and_without_extension(tmp_path: Path) -> None:
    model = make_gguf(tmp_path / "small.gguf")
    assert find_file(tmp_path, "small") == model
    assert find_file(tmp_path, "small.gguf") == model
    assert find_file(tmp_path, "missing") is None


def test_find_file_split_by_base_name(tmp_path: Path) -> None:
    first = make_gguf(tmp_path / "big-00001-of-00002.gguf")
    make_gguf(tmp_path / "big-00002-of-00002.gguf")
    assert find_file(tmp_path, "big") == first


@pytest.mark.parametrize("name", ["../outside", "a/b", ".hidden", "/etc/passwd"])
def test_find_file_rejects_paths(tmp_path: Path, name: str) -> None:
    models_dir = tmp_path / "models"
    make_gguf(models_dir / "a" / "b.gguf")
    make_gguf(models_dir / ".hidden.gguf")
    make_gguf(tmp_path / "outside.gguf")
    assert find_file(models_dir, name) is None


def test_find_file_treats_name_literally(tmp_path: Path) -> None:
    make_gguf(tmp_path / "big-00001-of-00002.gguf")
    assert find_file(tmp_path, "*") is None


def test_iter_files_lists_split_models_once_and_skips_incomplete(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    make_gguf(tmp_path / "small.gguf", size=10)
    for i in (1, 2):
        make_gguf(tmp_path / f"big-{i:05d}-of-00002.gguf", size=100)
    make_gguf(tmp_path / "broken-00001-of-00002.gguf")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger=models.__name__):
        found = {f.ref: f for f in iter_files("hf", tmp_path)}
    assert set(found) == {"hf/big", "hf/small"}
    assert found["hf/big"].size == 200
    assert found["hf/big"].container_path == "/models/hf/big-00001-of-00002.gguf"
    assert found["hf/small"].size == 10
    assert "broken" in caplog.text


def test_iter_files_missing_dir_is_empty(tmp_path: Path) -> None:
    assert list(iter_files("local", tmp_path / "nope")) == []


def test_is_gguf(tmp_path: Path) -> None:
    assert is_gguf(make_gguf(tmp_path / "ok.gguf"))
    other = tmp_path / "other.gguf"
    other.write_bytes(b"PK\x03\x04")
    assert not is_gguf(other)
    empty = tmp_path / "empty.gguf"
    empty.write_bytes(b"")
    assert not is_gguf(empty)


def test_human_size() -> None:
    assert human_size(0) == "0.0 B"
    assert human_size(1023) == "1023.0 B"
    assert human_size(1024) == "1.0 KiB"
    assert human_size(int(8.6 * 1024**3)) == "8.6 GiB"
    assert human_size(3 * 1024**4) == "3.0 TiB"


def _gguf_with_arch(path, arch: str, kv_count: int = 1):
    key = b"general.architecture"
    value = arch.encode()
    path.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, kv_count)
        + struct.pack("<Q", len(key))
        + key
        + struct.pack("<IQ", 8, len(value))
        + value
    )
    return path


def test_gguf_architecture_reads_first_kv(tmp_path):
    assert gguf_architecture(_gguf_with_arch(tmp_path / "a.gguf", "qwen3moe")) == "qwen3moe"
    assert gguf_architecture(_gguf_with_arch(tmp_path / "b.gguf", "llama", kv_count=0)) is None
    assert gguf_architecture(make_gguf(tmp_path / "c.gguf")) is None  # truncated/zeroed header
    (tmp_path / "d.gguf").write_bytes(b"NOPE" + b"\0" * 60)
    assert gguf_architecture(tmp_path / "d.gguf") is None


def test_dangling_symlink_is_skipped(tmp_path):
    (tmp_path / "gone-Q4_0.gguf").symlink_to(tmp_path / "missing.gguf")
    make_gguf(tmp_path / "ok-Q4_0.gguf")

    assert [f.ref for f in models.iter_files("hf", tmp_path)] == ["hf/ok-Q4_0"]


def test_find_ollama_with_registry_port(tmp_path):
    make_ollama_model(tmp_path, "m", "v1", registry="localhost:5000", namespace="me")

    assert models.find_ollama(tmp_path, "localhost:5000/me/m:v1").tag == "v1"
    assert models.find_ollama(tmp_path, "localhost:5000/me/m") is None  # latest does not exist


def test_outside_mount(tmp_path):
    inside = make_gguf(tmp_path / "d" / "a.gguf")
    (tmp_path / "d" / "rel.gguf").symlink_to("a.gguf")
    (tmp_path / "d" / "out.gguf").symlink_to(make_gguf(tmp_path / "x.gguf"))
    parts = [inside, tmp_path / "d" / "rel.gguf", tmp_path / "d" / "out.gguf"]

    assert models.outside_mount(parts, tmp_path / "d") == [tmp_path / "d" / "out.gguf"]
