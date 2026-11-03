"""Locate the stack directory and resolve settings from ``.env`` and the shell.

Precedence matches compose: shell environment > ``.env`` > built-in default.
Relative paths are resolved against the project directory, exactly like the
bind mounts in ``compose.yaml``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from modelctl import envfile
from modelctl.models import FILE_MOUNTS

MARKER_FILES = ("compose.yaml", "llama-entrypoint.sh")

# Defaults shared with compose.yaml (keep both in sync).
DEFAULTS = {
    "OLLAMA_STORE": "./models/ollama",
    "HF_MODELS_DIR": "./models/gguf",
    "LOCAL_MODELS_DIR": "./.models",
    "LLAMA_PORT": "8081",
    "WEBUI_PORT": "3000",
    "BIND_ADDRESS": "127.0.0.1",
}


class ProjectNotFoundError(RuntimeError):
    """Raised when no stack directory can be located."""


def _is_project(path: Path) -> bool:
    return all((path / name).is_file() for name in MARKER_FILES)


def find_project_dir(start: Path | None = None) -> Path:
    """Find the stack directory.

    Order: ``$MODELCTL_PROJECT_DIR``, then ``start`` (default: cwd) and its
    parents, then the source checkout this package was installed from.
    """
    if explicit := os.environ.get("MODELCTL_PROJECT_DIR"):
        path = Path(explicit).expanduser().resolve()
        if not _is_project(path):
            raise ProjectNotFoundError(f"MODELCTL_PROJECT_DIR={explicit} has no {MARKER_FILES[0]}")
        return path
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents, Path(__file__).resolve().parents[2]):
        if _is_project(candidate):
            return candidate
    raise ProjectNotFoundError(
        "cannot find the stack directory (compose.yaml + llama-entrypoint.sh); "
        "run modelctl from inside it or set MODELCTL_PROJECT_DIR"
    )


@dataclass
class Settings:
    """Effective configuration for one stack directory."""

    project_dir: Path
    environ: dict[str, str] = field(default_factory=lambda: dict(os.environ))

    @property
    def env_file(self) -> Path:
        return self.project_dir / ".env"

    @property
    def example_file(self) -> Path:
        return self.project_dir / ".env.example"

    @property
    def override_file(self) -> Path:
        return self.project_dir / "compose.override.yaml"

    def file_values(self) -> dict[str, str]:
        """Values as written in ``.env`` (no shell overrides, no defaults)."""
        return envfile.read(self.env_file)

    def get(self, key: str) -> str:
        """Effective value: shell > ``.env`` > default > empty string.

        Empty values fall back to the default, like compose's ``${KEY:-default}``.
        """
        if key in self.environ:
            return self.environ[key] or DEFAULTS.get(key, "")
        return self.file_values().get(key) or DEFAULTS.get(key, "")

    def path(self, key: str) -> Path:
        """Effective value of a path key, resolved against the project dir."""
        return (self.project_dir / Path(self.get(key)).expanduser()).resolve()

    @property
    def ollama_store(self) -> Path:
        return self.path("OLLAMA_STORE")

    @property
    def hf_dir(self) -> Path:
        return self.path("HF_MODELS_DIR")

    @property
    def local_dir(self) -> Path:
        return self.path("LOCAL_MODELS_DIR")

    def model_path(self) -> Path | None:
        """Host path of the selected model (first part for split GGUFs)."""
        if model_file := self.get("MODEL_FILE"):
            mounts = {FILE_MOUNTS["hf"]: self.hf_dir, FILE_MOUNTS["local"]: self.local_dir}
            container = PurePosixPath(model_file)
            host_dir = mounts.get(str(container.parent))
            return host_dir / container.name if host_dir else None
        if blob := self.get("MODEL_BLOB"):
            return self.ollama_store / "blobs" / blob
        return None

    def write(self, updates: dict[str, str]) -> None:
        """Write ``updates`` into ``.env`` (seeded from ``.env.example``)."""
        envfile.update(self.env_file, updates, template=self.example_file)
