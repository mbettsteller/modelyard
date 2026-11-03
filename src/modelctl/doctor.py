"""``modelctl doctor``: diagnose the stack and say how to fix what's wrong."""

from __future__ import annotations

import json
import shutil
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from modelctl import backends, hardware
from modelctl.config import Settings
from modelctl.models import OLLAMA_ONLY_ARCHS, gguf_architecture, gguf_parts, human_size, is_gguf, outside_mount

OK, INFO, WARN, FAIL = "ok", "info", "warn", "fail"

DRI_DIR = Path("/dev/dri")
KFD = Path("/dev/kfd")


@dataclass
class Check:
    status: str
    title: str
    hint: str = ""


def check_env(s: Settings) -> Iterator[Check]:
    if s.env_file.is_file():
        yield Check(OK, f".env found ({s.env_file})")
    else:
        yield Check(WARN, "no .env yet", "run: modelctl setup")


def check_runtime() -> Iterator[Check]:
    engines = [name for name in ("podman", "docker") if shutil.which(name)]
    if not engines:
        yield Check(FAIL, "no container engine found", "install podman (recommended) or docker")
        return
    yield Check(OK, f"container engine: {', '.join(engines)}")
    yield Check(OK, f"compose command: {backends.compose_command()}")


def check_backend(s: Settings, gpus: list[hardware.Gpu]) -> Iterator[Check]:
    for gpu in gpus:
        yield Check(INFO, f"GPU: {gpu.describe()}")
    if not gpus:
        yield Check(INFO, "no GPU detected")
    backend = s.get("LLAMA_BACKEND") or "vulkan"
    recommended = hardware.recommend_backend(gpus)
    if backend not in backends.BACKENDS:
        yield Check(FAIL, f"unknown LLAMA_BACKEND={backend}", f"run: modelctl setup --backend {recommended}")
        return
    if backend == recommended:
        yield Check(OK, f"backend: {backend}")
    else:
        yield Check(
            WARN,
            f"backend: {backend} (detected hardware suggests {recommended})",
            f"switch with: modelctl setup --backend {recommended}",
        )
    expected = backends.overlay_for(backend)
    if compose_file := s.get("COMPOSE_FILE"):  # manual alternative to the symlink
        if expected and expected not in compose_file:
            yield Check(FAIL, f"COMPOSE_FILE={compose_file} lacks {expected}", f"add :{expected} to COMPOSE_FILE")
        else:
            yield Check(INFO, f"overlays from COMPOSE_FILE={compose_file}")
        yield from check_devices(backend)
        return
    active = backends.active_overlay(s)
    if active == "user":
        yield Check(INFO, "compose.override.yaml is hand-written; make sure it matches the backend")
    elif active != expected:
        yield Check(
            FAIL, f"compose.override.yaml does not match backend {backend}", f"run: modelctl setup --backend {backend}"
        )
    yield from check_devices(backend)


def check_devices(backend: str) -> Iterator[Check]:
    if backend in ("vulkan", "rocm"):
        if not DRI_DIR.is_dir():
            yield Check(FAIL, f"{DRI_DIR} missing - no GPU driver loaded", "install the GPU driver (Mesa for Vulkan)")
        elif shutil.which("podman") and any(node.stat().st_mode & 0o006 != 0o006 for node in DRI_DIR.glob("renderD*")):
            yield Check(
                WARN,
                f"{DRI_DIR}/renderD* is not world-accessible; rootless Podman drops your render group",
                "add `group_add: [keep-groups]` to the llama service in a compose.override.yaml",
            )
    if backend == "rocm" and not KFD.exists():
        yield Check(FAIL, "/dev/kfd missing - ROCm needs the amdgpu KFD", "use the vulkan backend instead")
    if backend == "cuda" and shutil.which("podman") and not hardware.nvidia_cdi_available():
        yield Check(
            FAIL,
            "no NVIDIA CDI spec - rootless Podman cannot see the GPU",
            "install nvidia-container-toolkit, then: sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml",
        )


def check_model_dirs(s: Settings) -> Iterator[Check]:
    for key in ("OLLAMA_STORE", "HF_MODELS_DIR", "LOCAL_MODELS_DIR"):
        path = s.path(key)
        if path.is_dir():
            yield Check(OK, f"{key}: {path}")
        else:
            yield Check(INFO, f"{key}: {path} (missing, created on first start)")


def check_model(s: Settings, gpus: list[hardware.Gpu]) -> Iterator[Check]:
    if not (s.get("MODEL_FILE") or s.get("MODEL_BLOB")):
        yield Check(FAIL, "no model selected", "run: modelctl list, then modelctl use <model>")
        return
    name = s.get("MODEL_NAME") or "?"
    path = s.model_path()
    if path is None or not path.is_file():
        yield Check(
            FAIL,
            f"model {name}: file not found ({path or s.get('MODEL_FILE')})",
            "check the model dir settings or re-run: modelctl use <model>",
        )
        return
    parts = gguf_parts(path)
    if parts is None:
        yield Check(FAIL, f"model {name}: split GGUF is missing parts")
        return
    if not is_gguf(path):
        yield Check(FAIL, f"model {name}: {path} is not a GGUF file")
        return
    if path != parts[0]:
        yield Check(FAIL, f"model {name}: MODEL_FILE points at a later split part", f"re-run: modelctl use {name}")
        return
    if hidden := outside_mount(parts, path.parent):
        yield Check(
            FAIL,
            f"model {name}: {hidden[0].name} is a symlink outside its model dir; the container cannot follow it",
            "copy the file into the model dir or point the dir setting at its real location",
        )
        return
    size = sum(p.stat().st_size for p in parts)
    arch = gguf_architecture(path)
    if arch in OLLAMA_ONLY_ARCHS:
        yield Check(
            FAIL,
            f"model {name}: architecture '{arch}' is Ollama-specific; llama.cpp cannot load it",
            OLLAMA_ONLY_ARCHS[arch],
        )
        return
    yield Check(OK, f"model {name} ({human_size(size)}{', ' + arch if arch else ''})")
    yield from check_fit(s, size, gpus)


def check_fit(s: Settings, size: int, gpus: list[hardware.Gpu]) -> Iterator[Check]:
    """Rough memory-fit advice for the selected model (weights only, no KV cache)."""
    backend = s.get("LLAMA_BACKEND") or "vulkan"
    vram = 0 if backend == "cpu" else sum(g.vram or 0 for g in gpus if g.discrete is not False)
    ram = hardware.total_ram() or 0
    if not ram:
        return
    if size > vram + ram:
        if s.get("NO_REPACK") == "1" and s.get("N_CPU_MOE"):
            yield Check(OK, "model exceeds RAM+VRAM; mmap streaming flags are set (expect <1 t/s)")
        else:
            yield Check(
                WARN,
                f"model ({human_size(size)}) exceeds RAM+VRAM ({human_size(vram + ram)})",
                "for MoE models: modelctl use <model> --n-cpu-moe 999 --no-repack --no-warmup --load-mode mmap",
            )
    elif vram and size > vram and not (s.get("N_CPU_MOE") or s.get("NGL")):
        yield Check(
            WARN,
            f"model ({human_size(size)}) exceeds VRAM ({human_size(vram)})",
            "offload partially: --n-cpu-moe N (MoE) or --ngl N (dense)",
        )


def check_server(s: Settings) -> Iterator[Check]:
    host = s.get("BIND_ADDRESS")
    host = "127.0.0.1" if host in ("", "0.0.0.0", "::") else host  # noqa: S104
    url = f"http://{host}:{s.get('LLAMA_PORT')}/health"
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:  # noqa: S310 - fixed localhost URL
            status = json.load(resp).get("status", "?")
        yield Check(OK, f"llama-server healthy at {url} (status: {status})")
    except urllib.error.HTTPError as exc:
        yield Check(WARN, f"llama-server at {url} answered HTTP {exc.code} (still loading?)")
    except (OSError, ValueError):
        cmd = backends.compose_command()
        yield Check(INFO, f"llama-server not reachable at {url}", f"start with: {cmd} up -d")


def run_checks(s: Settings) -> list[Check]:
    gpus = hardware.detect_gpus()
    return [
        *check_env(s),
        *check_runtime(),
        *check_backend(s, gpus),
        *check_model_dirs(s),
        *check_model(s, gpus),
        *check_server(s),
    ]
