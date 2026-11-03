"""Shared fixtures: a throwaway stack directory and fake model stores."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modelctl import hardware
from modelctl.config import DEFAULTS, Settings

REPO = Path(__file__).resolve().parents[1]
ENV_KEYS = (
    *DEFAULTS,
    "MODELCTL_PROJECT_DIR",
    "LLAMA_BACKEND",
    "GGML_VK_VISIBLE_DEVICES",
    "MODEL_NAME",
    "MODEL_BLOB",
    "MODEL_FILE",
    "LLAMA_EXTRA_ARGS",
    "CTX_SIZE",
    "NGL",
    "N_CPU_MOE",
    "NO_REPACK",
    "LOAD_MODE",
    "NO_WARMUP",
    "CACHE_TYPE",
)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A minimal stack dir (real compose/overlay files), used as cwd and $HOME.

    Shell overrides for all stack keys are removed, and hardware probes are
    stubbed to "no tools installed" so tests never depend on the host.
    """
    root = tmp_path / "stack"
    root.mkdir()
    for name in ("compose.yaml", "llama-entrypoint.sh", ".env.example"):
        (root / name).write_text((REPO / name).read_text(encoding="utf-8"), encoding="utf-8")
    (root / "backends").mkdir()
    for overlay in (REPO / "backends").glob("*.yaml"):
        (root / "backends" / overlay.name).write_text(overlay.read_text(encoding="utf-8"), encoding="utf-8")
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(root)
    monkeypatch.setattr(hardware, "run", lambda *_a, **_k: None)
    monkeypatch.setattr(hardware, "DRM_ROOT", tmp_path / "no-drm")
    return root


@pytest.fixture
def settings(project: Path) -> Settings:
    return Settings(project, environ={})


def make_gguf(path: Path, size: int = 64) -> Path:
    """Write a fake GGUF file (valid magic) of ``size`` bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + b"\0" * (size - 4))
    return path


def make_ollama_model(
    store: Path,
    name: str,
    tag: str = "latest",
    *,
    size: int = 64,
    projector: bool = False,
    namespace: str = "library",
    registry: str = "registry.ollama.ai",
) -> str:
    """Create manifest + blobs for ``name:tag`` in a fake Ollama store; returns the model blob name."""
    blobs = store / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    digest = f"sha256:{abs(hash((name, tag))):064d}"[:71]
    blob = digest.replace(":", "-")
    make_gguf(blobs / blob, size)
    config_digest = f"sha256:{abs(hash((name, tag, 'cfg'))):064d}"[:71]
    (blobs / config_digest.replace(":", "-")).write_text(json.dumps({"model_type": "8B", "file_type": "Q4_K_M"}))
    layers = [{"mediaType": "application/vnd.ollama.image.model", "digest": digest, "size": size}]
    if projector:
        proj_digest = f"sha256:{abs(hash((name, tag, 'proj'))):064d}"[:71]
        make_gguf(blobs / proj_digest.replace(":", "-"))
        layers.append({"mediaType": "application/vnd.ollama.image.projector", "digest": proj_digest, "size": 64})
    manifest = store / "manifests" / registry / namespace / name / tag
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"config": {"digest": config_digest}, "layers": layers}))
    return blob
