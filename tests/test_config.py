"""Tests for project discovery and settings resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from modelctl import config
from modelctl.config import DEFAULTS, ProjectNotFoundError, Settings, find_project_dir


def test_find_project_dir_from_cwd(project: Path) -> None:
    assert find_project_dir() == project.resolve()


def test_find_project_dir_walks_up_from_subdir(project: Path) -> None:
    sub = project / "a" / "b"
    sub.mkdir(parents=True)
    assert find_project_dir(sub) == project.resolve()


def test_find_project_dir_env_override(project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("MODELCTL_PROJECT_DIR", str(project))
    assert find_project_dir() == project.resolve()


def test_find_project_dir_env_override_invalid(project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODELCTL_PROJECT_DIR", str(tmp_path))
    # An explicit but wrong directory is an error, even though cwd is a valid project.
    with pytest.raises(ProjectNotFoundError, match="MODELCTL_PROJECT_DIR"):
        find_project_dir()


def test_find_project_dir_needs_both_marker_files(project: Path) -> None:
    (project / "llama-entrypoint.sh").unlink()
    assert not config._is_project(project)


def test_find_project_dir_not_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MODELCTL_PROJECT_DIR", raising=False)
    # Hide the source-checkout fallback so the real repo is not found.
    monkeypatch.setattr(config, "__file__", str(tmp_path / "pkg" / "src" / "modelctl" / "config.py"))
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ProjectNotFoundError, match="MODELCTL_PROJECT_DIR"):
        find_project_dir(empty)


def test_get_precedence_environ_over_file_over_default(project: Path) -> None:
    (project / ".env").write_text("LLAMA_PORT=9000\nWEBUI_PORT=4000\n", encoding="utf-8")
    s = Settings(project, environ={"LLAMA_PORT": "9999"})
    assert s.get("LLAMA_PORT") == "9999"
    assert s.get("WEBUI_PORT") == "4000"
    assert s.get("BIND_ADDRESS") == DEFAULTS["BIND_ADDRESS"]
    assert s.get("UNKNOWN_KEY") == ""


def test_get_empty_file_value_falls_back_to_default(project: Path, settings: Settings) -> None:
    (project / ".env").write_text("LLAMA_PORT=\n", encoding="utf-8")
    assert settings.get("LLAMA_PORT") == DEFAULTS["LLAMA_PORT"]


def test_get_empty_environ_value_falls_back_to_default(project: Path) -> None:
    s = Settings(project, environ={"HF_MODELS_DIR": ""})
    assert s.hf_dir == (project / DEFAULTS["HF_MODELS_DIR"]).resolve()


def test_paths_resolve_relative_to_project(project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # cwd must not matter
    absolute = tmp_path / "abs-store"
    (project / ".env").write_text(f"OLLAMA_STORE={absolute}\nLOCAL_MODELS_DIR=sub/../fast\n", encoding="utf-8")
    s = Settings(project, environ={"HF_MODELS_DIR": "~/gguf"})
    assert s.ollama_store == absolute
    assert s.local_dir == (project / "fast").resolve()
    assert s.hf_dir == (Path.home() / "gguf").resolve()


def test_default_paths(project: Path, settings: Settings) -> None:
    assert settings.hf_dir == (project / "models" / "gguf").resolve()
    assert settings.local_dir == (project / ".models").resolve()


def test_model_path_from_model_file(project: Path) -> None:
    hf = Settings(project, environ={"MODEL_FILE": "/models/hf/a-00001-of-00002.gguf"})
    assert hf.model_path() == hf.hf_dir / "a-00001-of-00002.gguf"
    local = Settings(project, environ={"MODEL_FILE": "/models/local/b.gguf"})
    assert local.model_path() == local.local_dir / "b.gguf"


def test_model_path_unknown_mount_is_none(project: Path) -> None:
    assert Settings(project, environ={"MODEL_FILE": "/models/other/x.gguf"}).model_path() is None
    assert Settings(project, environ={"MODEL_FILE": "/models/hf/sub/x.gguf"}).model_path() is None


def test_model_path_from_blob(project: Path) -> None:
    s = Settings(project, environ={"MODEL_BLOB": "sha256-abc"})
    assert s.model_path() == s.ollama_store / "blobs" / "sha256-abc"


def test_model_path_file_wins_over_blob(project: Path) -> None:
    s = Settings(project, environ={"MODEL_FILE": "/models/local/b.gguf", "MODEL_BLOB": "sha256-abc"})
    assert s.model_path() == s.local_dir / "b.gguf"


def test_model_path_none_without_model(settings: Settings) -> None:
    assert settings.model_path() is None


def test_write_seeds_env_from_example(project: Path, settings: Settings) -> None:
    settings.write({"MODEL_NAME": "demo"})
    assert settings.file_values()["MODEL_NAME"] == "demo"
    # Seeded from .env.example: every key of the example is present.
    example_keys = set(config.envfile.read(settings.example_file))
    assert example_keys <= set(settings.file_values())
