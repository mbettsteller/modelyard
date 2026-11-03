"""GPU backend selection via a ``compose.override.yaml`` symlink.

``compose.yaml`` is the Vulkan stack (AMD, Intel, most GPUs via ``/dev/dri``).
Other backends are small overlays in ``backends/``. Both podman-compose and
docker compose auto-merge ``compose.override.yaml``, so selecting a backend is
just pointing that symlink at the right overlay - no wrapper needed.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from modelctl.config import Settings

BACKENDS = {
    "vulkan": "AMD / Intel / generic GPUs via Vulkan (default, no extra drivers)",
    "cuda": "NVIDIA GPUs via CUDA (needs nvidia-container-toolkit / CDI)",
    "rocm": "AMD GPUs via ROCm (experimental; Vulkan is usually as fast)",
    "cpu": "no GPU, CPU-only inference",
}
OVERLAY_DIR = "backends"


class BackendError(RuntimeError):
    """Raised when the backend overlay cannot be applied safely."""


def overlay_for(backend: str) -> str | None:
    """Relative overlay path for ``backend`` (``None`` for the Vulkan base)."""
    if backend not in BACKENDS:
        raise BackendError(f"unknown backend {backend!r} (choose from {', '.join(BACKENDS)})")
    return None if backend == "vulkan" else f"{OVERLAY_DIR}/{backend}.yaml"


def active_overlay(settings: Settings) -> str | None:
    """Overlay the override symlink points to, ``None`` if absent.

    Returns ``"user"`` for a hand-written ``compose.override.yaml``.
    """
    override = settings.override_file
    if override.is_symlink():
        target = Path(override.readlink()).as_posix()
        return target if target.startswith(f"{OVERLAY_DIR}/") else "user"
    return "user" if override.exists() else None


def apply(settings: Settings, backend: str) -> None:
    """Point ``compose.override.yaml`` at the overlay for ``backend``.

    Never touches a user-written override file.
    """
    overlay = overlay_for(backend)
    if overlay and not (settings.project_dir / overlay).is_file():
        raise BackendError(f"missing overlay {overlay}")
    if active_overlay(settings) == "user":
        raise BackendError(
            f"{settings.override_file.name} is not managed by modelctl; remove it or merge "
            f"{overlay or 'nothing (vulkan is the base)'} into it yourself"
        )
    settings.override_file.unlink(missing_ok=True)
    if overlay:
        settings.override_file.symlink_to(overlay)


def compose_command() -> str:
    """The compose CLI to suggest to the user."""
    if shutil.which("podman-compose"):
        return "podman-compose"
    if shutil.which("docker"):
        return "docker compose"
    return "podman compose"
