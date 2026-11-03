"""Model discovery: the Ollama blob store and plain GGUF directories.

Ollama stores weights as content-addressed blobs that are plain GGUF files, so
llama.cpp can serve them in place. The store is only ever read, never written.
"""

from __future__ import annotations

import glob
import json
import logging
import re
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

MODEL_MEDIA = "application/vnd.ollama.image.model"
PROJECTOR_MEDIA = "application/vnd.ollama.image.projector"
GGUF_MAGIC = b"GGUF"

# Container mount points (see compose.yaml).
BLOB_MOUNT = "/models/blobs"
FILE_MOUNTS = {"hf": "/models/hf", "local": "/models/local"}

# llama.cpp split-GGUF naming: <base>-00001-of-00003.gguf
PART_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
QUANT_RE = re.compile(r"((?:UD-)?(?:I?Q\d|MXFP\d|TQ\d|F16|BF16|F32)[A-Za-z0-9_]*)$", re.IGNORECASE)


def human_size(nbytes: float) -> str:
    """Format a byte count with binary units, e.g. ``8.6 GiB``."""
    for unit in ("B", "KiB", "MiB", "GiB"):
        if nbytes < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TiB"


def is_gguf(path: Path) -> bool:
    """True if ``path`` starts with the GGUF magic bytes."""
    with path.open("rb") as fh:
        return fh.read(4) == GGUF_MAGIC


# Architectures some Ollama builds write that upstream llama.cpp cannot load.
OLLAMA_ONLY_ARCHS = {"glm4moelite": "use an upstream GGUF (e.g. from Hugging Face) via hf/<name>"}


def gguf_architecture(path: Path) -> str | None:
    """``general.architecture`` of a GGUF, or ``None`` if not readable.

    Reads only the first metadata entry, where gguf writers put the architecture.
    """
    # ponytail: first-KV only; walk all KVs if some writer ever reorders them
    try:
        with path.open("rb") as fh:
            header = fh.read(24)  # magic, version u32, tensor_count u64, kv_count u64
            if len(header) < 24 or header[:4] != GGUF_MAGIC or struct.unpack_from("<Q", header, 16)[0] == 0:
                return None
            (key_len,) = struct.unpack("<Q", fh.read(8))
            if key_len > 256 or fh.read(key_len) != b"general.architecture":
                return None
            value_type, value_len = struct.unpack("<IQ", fh.read(12))
            if value_type != 8 or value_len > 256:  # 8 = string
                return None
            return fh.read(value_len).decode("utf-8", "replace")
    except (OSError, struct.error):
        return None


def digest_to_filename(digest: str) -> str:
    return digest.replace(":", "-")


@dataclass
class OllamaModel:
    """One ``name:tag`` resolved from an Ollama manifest."""

    name: str
    tag: str
    store: Path
    model_blob: str | None = None
    projector_blob: str | None = None
    size: int = 0
    params: str = "?"
    quant: str = "?"

    @property
    def ref(self) -> str:
        return f"{self.name}:{self.tag}"

    @property
    def blob_path(self) -> Path | None:
        return self.store / "blobs" / self.model_blob if self.model_blob else None

    @classmethod
    def from_manifest(cls, name: str, tag: str, manifest_path: Path, store: Path) -> OllamaModel:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model = cls(name=name, tag=tag, store=store)
        for layer in manifest.get("layers", []):
            if layer["mediaType"] == MODEL_MEDIA:
                model.model_blob = digest_to_filename(layer["digest"])
                model.size = layer["size"]
            elif layer["mediaType"] == PROJECTOR_MEDIA:
                model.projector_blob = digest_to_filename(layer["digest"])
        if config_digest := manifest.get("config", {}).get("digest"):
            config_path = store / "blobs" / digest_to_filename(config_digest)
            if config_path.is_file():
                config = json.loads(config_path.read_text(encoding="utf-8"))
                model.params = config.get("model_type") or "?"
                model.quant = config.get("file_type") or "?"
        return model


def iter_ollama(store: Path) -> Iterator[OllamaModel]:
    """Yield every model in an Ollama store; nothing if the store is absent."""
    root = store / "manifests"
    if not root.is_dir():
        return
    for manifest_path in sorted(root.rglob("*")):
        rel = manifest_path.relative_to(root)
        # layout: manifests/<registry>/<namespace>/<name>/<tag>
        if not manifest_path.is_file() or len(rel.parts) != 4:
            continue
        registry, namespace, name, tag = rel.parts
        if registry != "registry.ollama.ai":
            display = str(rel.parent)
        else:  # how `ollama list` shows it: qwen3, or someuser/mymodel
            display = name if namespace == "library" else f"{namespace}/{name}"
        try:
            yield OllamaModel.from_manifest(display, tag, manifest_path, store)
        except (json.JSONDecodeError, KeyError, OSError) as exc:
            log.warning("skipping unreadable manifest %s: %s", rel, exc)


def find_ollama(store: Path, ref: str) -> OllamaModel | None:
    """Resolve ``name[:tag]`` (tag defaults to ``latest``)."""
    name, sep, tag = ref.rpartition(":")
    if not sep or "/" in tag:  # no tag (a ':' may belong to a registry port)
        name, tag = ref, "latest"
    return next((m for m in iter_ollama(store) if (m.name, m.tag) == (name, tag)), None)


def gguf_parts(first_part: Path) -> list[Path] | None:
    """All files of a (possibly split) GGUF, or ``None`` if parts are missing."""
    match = PART_RE.search(first_part.name)
    if not match:
        return [first_part] if first_part.is_file() else None
    base = first_part.name[: match.start()]
    total = int(match.group(2))
    parts = [first_part.parent / f"{base}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
    return parts if all(p.is_file() for p in parts) else None


def display_stem(path: Path) -> str:
    """Filename without ``.gguf`` and any ``-0000N-of-0000M`` part suffix."""
    return PART_RE.sub("", path.name).removesuffix(".gguf")


def guess_quant(stem: str) -> str:
    """Best-effort quantization label from a GGUF filename stem."""
    match = QUANT_RE.search(stem)
    return match.group(1) if match else "?"


def find_file(directory: Path, name: str) -> Path | None:
    """Resolve ``name`` (with or without ``.gguf``/part suffix) in ``directory``.

    For split models this returns the first part.
    """
    if "/" in name or name.startswith("."):
        return None  # refs are bare filenames; never escape the model dir
    for candidate in (directory / name, directory / f"{name}.gguf"):
        if candidate.is_file():
            return candidate
    first = sorted(directory.glob(f"{glob.escape(name)}-00001-of-*.gguf"))
    return first[0] if first else None


def outside_mount(parts: list[Path], directory: Path) -> list[Path]:
    """Parts whose real location is outside ``directory`` (e.g. symlinks).

    Only ``directory`` is bind-mounted, so llama-server cannot open these.
    """
    root = directory.resolve()
    return [p for p in parts if not p.resolve().is_relative_to(root)]


@dataclass
class GgufFile:
    """A GGUF (possibly split) from a plain model directory."""

    prefix: str
    first_part: Path
    parts: list[Path]

    @property
    def ref(self) -> str:
        return f"{self.prefix}/{display_stem(self.first_part)}"

    @property
    def size(self) -> int:
        return sum(p.stat().st_size for p in self.parts)

    @property
    def container_path(self) -> str:
        return f"{FILE_MOUNTS[self.prefix]}/{self.first_part.name}"


def iter_files(prefix: str, directory: Path) -> Iterator[GgufFile]:
    """Yield the GGUF models in ``directory`` (split models once, by first part)."""
    if not directory.is_dir():
        return
    for gguf in sorted(directory.glob("*.gguf")):
        match = PART_RE.search(gguf.name)
        if match and int(match.group(1)) != 1:
            continue  # later parts are covered by their first part
        parts = gguf_parts(gguf)
        if parts is None:
            log.warning("%s/%s: missing parts, skipping", prefix, gguf.name)
            continue
        yield GgufFile(prefix, gguf, parts)
