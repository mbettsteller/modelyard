"""Backend selection through the compose.override.yaml symlink."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import REPO

from modelctl import backends
from modelctl.backends import BACKENDS, BackendError
from modelctl.config import Settings


def test_overlay_for() -> None:
    assert backends.overlay_for("vulkan") is None
    assert backends.overlay_for("cuda") == "backends/cuda.yaml"
    with pytest.raises(BackendError, match="unknown backend 'metal'"):
        backends.overlay_for("metal")


@pytest.mark.parametrize("backend", ["cuda", "rocm", "cpu"])
def test_apply_creates_relative_symlink(settings: Settings, backend: str) -> None:
    backends.apply(settings, backend)
    link = settings.override_file
    assert link.is_symlink()
    assert link.readlink() == Path(f"backends/{backend}.yaml")  # relative: survives moving the checkout
    assert link.resolve() == (settings.project_dir / "backends" / f"{backend}.yaml").resolve()
    assert backends.active_overlay(settings) == f"backends/{backend}.yaml"


def test_apply_switches_and_resets_to_vulkan(settings: Settings) -> None:
    backends.apply(settings, "cuda")
    backends.apply(settings, "cpu")
    assert backends.active_overlay(settings) == "backends/cpu.yaml"
    backends.apply(settings, "vulkan")
    assert not settings.override_file.is_symlink()
    assert backends.active_overlay(settings) is None
    backends.apply(settings, "vulkan")  # idempotent without an override


def test_apply_replaces_dangling_managed_symlink(settings: Settings) -> None:
    settings.override_file.symlink_to("backends/gone.yaml")
    backends.apply(settings, "rocm")
    assert backends.active_overlay(settings) == "backends/rocm.yaml"


def test_apply_missing_overlay_file(settings: Settings) -> None:
    (settings.project_dir / "backends" / "rocm.yaml").unlink()
    with pytest.raises(BackendError, match=r"missing overlay backends/rocm\.yaml"):
        backends.apply(settings, "rocm")
    assert not settings.override_file.is_symlink()


@pytest.mark.parametrize("backend", ["cuda", "vulkan"])
def test_apply_refuses_user_override_file(settings: Settings, backend: str) -> None:
    settings.override_file.write_text("services: {}\n")
    with pytest.raises(BackendError, match="not managed by modelctl"):
        backends.apply(settings, backend)
    assert settings.override_file.read_text() == "services: {}\n"
    assert backends.active_overlay(settings) == "user"


def test_apply_refuses_foreign_symlink(settings: Settings, tmp_path: Path) -> None:
    mine = tmp_path / "my-override.yaml"
    mine.write_text("services: {}\n")
    settings.override_file.symlink_to(mine)
    assert backends.active_overlay(settings) == "user"
    with pytest.raises(BackendError):
        backends.apply(settings, "cpu")
    assert settings.override_file.readlink() == mine


def test_compose_command_preference(monkeypatch: pytest.MonkeyPatch) -> None:
    installed: set[str] = set()
    monkeypatch.setattr(backends.shutil, "which", lambda name: f"/usr/bin/{name}" if name in installed else None)
    assert backends.compose_command() == "podman compose"
    installed.add("docker")
    assert backends.compose_command() == "docker compose"
    installed.add("podman-compose")
    assert backends.compose_command() == "podman-compose"


def test_repo_ships_an_overlay_per_backend() -> None:
    for name in ("compose.yaml", *(p.relative_to(REPO) for p in (REPO / "backends").glob("*.yaml"))):
        text = (REPO / name).read_text(encoding="utf-8")
        assert "services:" in text, name
        assert "llama:" in text, name
    for backend in BACKENDS:
        overlay = backends.overlay_for(backend)
        assert overlay is None or (REPO / overlay).is_file(), backend
