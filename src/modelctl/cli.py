"""modelctl - pick models and configure the llama.cpp + Open WebUI compose stack.

Writes the selection into the stack's ``.env`` file, which ``compose.yaml``
consumes. Model stores are only ever read, never written.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from modelctl import __version__, backends, doctor, hardware
from modelctl.config import DEFAULTS, ProjectNotFoundError, Settings, find_project_dir
from modelctl.envfile import EnvFileError
from modelctl.models import (
    BLOB_MOUNT,
    FILE_MOUNTS,
    GgufFile,
    find_file,
    find_ollama,
    gguf_parts,
    guess_quant,
    human_size,
    is_gguf,
    iter_files,
    iter_ollama,
    outside_mount,
)

# Reset on every `use` so big-model settings never leak into the next model.
TUNING_KEYS = ("NGL", "N_CPU_MOE", "NO_REPACK", "LOAD_MODE", "NO_WARMUP", "CACHE_TYPE")
LOAD_MODES = ("auto", "none", "mmap", "mlock", "mmap+mlock", "dio")
CACHE_TYPES = ("f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl")
SYMBOLS = {doctor.OK: "✓", doctor.INFO: "·", doctor.WARN: "!", doctor.FAIL: "✗"}


class UserError(Exception):
    """A problem the user can fix; printed without a traceback."""


def file_sources(s: Settings) -> dict[str, Path]:
    return {"hf": s.hf_dir, "local": s.local_dir}


def apply_hint() -> str:
    return f"apply with: {backends.compose_command()} up -d --force-recreate llama"


# --- list --------------------------------------------------------------------


def cmd_list(s: Settings, _args: argparse.Namespace) -> int:
    rows = []
    for m in iter_ollama(s.ollama_store):
        if m.model_blob:
            quant = m.quant + (" +vision" if m.projector_blob else "")
            rows.append((m.ref, m.params, quant, human_size(m.size), m.model_blob[:19]))
    for prefix, directory in file_sources(s).items():
        for f in iter_files(prefix, directory):
            note = "(file)" if len(f.parts) == 1 else f"({len(f.parts)} parts)"
            rows.append((f.ref, "?", guess_quant(f.ref), human_size(f.size), note))
    if not rows:
        raise UserError(
            f"no models found in {s.ollama_store}, {s.hf_dir} or {s.local_dir}\n"
            "  put .gguf files into one of those dirs, pull via Ollama, or fix paths with 'modelctl setup'"
        )
    header = ("MODEL", "PARAMS", "QUANT", "SIZE", "SOURCE")
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    for row in [header, *rows]:
        print("  ".join(col.ljust(w) for col, w in zip(row, widths, strict=True)).rstrip())
    return 0


# --- use ---------------------------------------------------------------------


def tuning_env(args: argparse.Namespace) -> dict[str, str]:
    """Tuning keys for `use`. All are reset except CTX_SIZE, which is set-only
    (users also edit it by hand; a plain `use` keeps it)."""
    env = {
        "NGL": "" if args.ngl is None else str(args.ngl),
        "N_CPU_MOE": "" if args.n_cpu_moe is None else str(args.n_cpu_moe),
        "NO_REPACK": "1" if args.no_repack else "",
        "LOAD_MODE": args.load_mode or "",
        "NO_WARMUP": "1" if args.no_warmup else "",
        "CACHE_TYPE": args.cache_type or "",
    }
    if args.ctx is not None:
        env["CTX_SIZE"] = str(args.ctx)
    return env


def resolve_file(s: Settings, ref: str) -> GgufFile:
    prefix, _, name = ref.partition("/")
    directory = file_sources(s)[prefix]
    first = find_file(directory, name)
    if first is None:
        raise UserError(f"no GGUF matching '{ref}' in {directory} - run 'modelctl list'")
    parts = gguf_parts(first)
    if parts is None:
        raise UserError(f"{first.name} is a split GGUF and not all parts are present")
    if not is_gguf(parts[0]):
        raise UserError(f"{parts[0]} is not a GGUF file")
    if hidden := outside_mount(parts, directory):
        raise UserError(
            f"{hidden[0]} is a symlink to {hidden[0].resolve()}, outside {directory}; the container only "
            "sees that dir - copy the file there or point the dir setting at the real location"
        )
    return GgufFile(prefix, parts[0], parts)  # always part 1 for split models


def cmd_use(s: Settings, args: argparse.Namespace) -> int:
    prefix = args.model.partition("/")[0]
    if prefix in FILE_MOUNTS:
        f = resolve_file(s, args.model)
        updates = {
            "MODEL_NAME": f.ref,
            "MODEL_BLOB": "",
            "MODEL_FILE": f.container_path,
            "LLAMA_EXTRA_ARGS": args.extra,
        }
        note = "" if len(f.parts) == 1 else f", {len(f.parts)} parts"
        summary = [f"selected {f.ref} ({guess_quant(f.ref)}, {human_size(f.size)}{note})", f"  file: {f.first_part}"]
    else:
        m = find_ollama(s.ollama_store, args.model)
        if m is None:
            raise UserError(f"model '{args.model}' not found in {s.ollama_store} - run 'modelctl list'")
        if not m.blob_path or not m.blob_path.is_file():
            raise UserError(f"blob for {m.ref} missing at {m.blob_path}")
        if not is_gguf(m.blob_path):
            raise UserError(f"{m.blob_path} is not a GGUF file")
        extra = [f"--mmproj {BLOB_MOUNT}/{m.projector_blob}"] if m.projector_blob else []
        extra += [args.extra] if args.extra else []
        updates = {
            "MODEL_NAME": m.ref,
            "MODEL_BLOB": m.model_blob or "",
            "MODEL_FILE": "",
            "LLAMA_EXTRA_ARGS": " ".join(extra),
        }
        summary = [f"selected {m.ref} ({m.params}, {m.quant}, {human_size(m.size)})", f"  blob: {m.blob_path}"]
        if m.projector_blob:
            summary.append(f"  vision projector: {m.projector_blob}")
    s.write({**updates, **tuning_env(args)})
    print("\n".join(summary))
    print_tuning(s)
    print(f"  wrote {s.env_file}")
    print(apply_hint())
    return 0


# --- show --------------------------------------------------------------------


def print_tuning(s: Settings) -> None:
    tuning = [f"{key}={s.get(key)}" for key in (*TUNING_KEYS, "CTX_SIZE") if s.get(key)]
    if tuning:
        print(f"  tuning: {' '.join(tuning)}")


def cmd_show(s: Settings, _args: argparse.Namespace) -> int:
    if not (s.get("MODEL_FILE") or s.get("MODEL_BLOB")):
        raise UserError("no model selected yet - run 'modelctl use <model>'")
    print(f"model:   {s.get('MODEL_NAME') or '?'}")
    print(f"{'file' if s.get('MODEL_FILE') else 'blob'}:    {s.model_path() or s.get('MODEL_FILE')}")
    print(f"backend: {s.get('LLAMA_BACKEND') or 'vulkan'}")
    print_tuning(s)
    if extra := s.get("LLAMA_EXTRA_ARGS"):
        print(f"extra:   {extra}")
    return 0


# --- setup -------------------------------------------------------------------


def setup_updates(s: Settings, args: argparse.Namespace, gpus: list[hardware.Gpu]) -> tuple[str, dict[str, str]]:
    """Backend and keys `setup` should write. Explicit flags always win;
    detected values only fill keys that are unset, so re-running is safe."""
    current = s.file_values()
    updates: dict[str, str] = {}
    backend = args.backend or s.get("LLAMA_BACKEND") or hardware.recommend_backend(gpus)
    if backend not in backends.BACKENDS:
        raise UserError(f"unknown LLAMA_BACKEND={backend}; choose with --backend {{{','.join(backends.BACKENDS)}}}")
    updates["LLAMA_BACKEND"] = backend
    flags = {"OLLAMA_STORE": args.ollama_store, "HF_MODELS_DIR": args.hf_dir, "LOCAL_MODELS_DIR": args.local_dir}
    for key, value in flags.items():
        if value is not None:
            updates[key] = str(value.expanduser().resolve())
    default_ollama = Path.home() / ".ollama" / "models"
    unset_store = current.get("OLLAMA_STORE", DEFAULTS["OLLAMA_STORE"]) in ("", DEFAULTS["OLLAMA_STORE"])
    if "OLLAMA_STORE" not in updates and unset_store and (default_ollama / "manifests").is_dir():
        updates["OLLAMA_STORE"] = str(default_ollama)  # reuse an existing Ollama install
    if backend == "vulkan" and not current.get("GGML_VK_VISIBLE_DEVICES"):
        updates["GGML_VK_VISIBLE_DEVICES"] = hardware.vulkan_visible_devices(gpus)
    return backend, {k: v for k, v in updates.items() if current.get(k) != v}


def cmd_setup(s: Settings, args: argparse.Namespace) -> int:
    gpus = hardware.detect_gpus()
    print("detected hardware:")
    for gpu in gpus or []:
        print(f"  GPU: {gpu.describe()}")
    if not gpus:
        print("  GPU: none")
    if ram := hardware.total_ram():
        print(f"  RAM: {human_size(ram)}")
    recommended = hardware.recommend_backend(gpus)
    backend, updates = setup_updates(s, args, gpus)
    print(
        f"backend: {backend} - {backends.BACKENDS[backend]}"
        + ("" if backend == recommended else f" (detected hardware suggests {recommended})")
    )
    for key, value in updates.items():
        print(f"  set {key}={value}")
    if not updates:
        print(f"  {s.env_file.name} already up to date")
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    try:
        backends.apply(s, backend)
    except backends.BackendError as exc:
        raise UserError(str(exc)) from exc
    if updates:
        s.write(updates)
        print(f"  wrote {s.env_file}")
    for key in ("OLLAMA_STORE", "HF_MODELS_DIR", "LOCAL_MODELS_DIR"):
        try:  # convenience only; compose creates missing bind dirs too
            s.path(key).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"  warning: cannot create {s.path(key)}: {exc}")
    cmd = backends.compose_command()
    print(
        "\nnext steps:\n  modelctl doctor\n  modelctl list\n  modelctl use <model>\n"
        f"  {cmd} up -d   # Open WebUI on http://localhost:{s.get('WEBUI_PORT')}"
    )
    return 0


# --- doctor ------------------------------------------------------------------


def cmd_doctor(s: Settings, _args: argparse.Namespace) -> int:
    checks = doctor.run_checks(s)
    for check in checks:
        print(f"{SYMBOLS[check.status]} {check.title}")
        if check.hint and check.status != doctor.OK:
            print(f"    → {check.hint}")
    failed = sum(c.status == doctor.FAIL for c in checks)
    warned = sum(c.status == doctor.WARN for c in checks)
    print(f"\n{failed} problem(s), {warned} warning(s)")
    return 1 if failed else 0


# --- entry point -------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="modelctl", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("setup", help="detect hardware and write paths/backend to .env")
    p.add_argument("--backend", choices=backends.BACKENDS, help="override the detected GPU backend")
    p.add_argument("--ollama-store", type=Path, metavar="DIR", help="Ollama models dir (has blobs/, manifests/)")
    p.add_argument("--hf-dir", type=Path, metavar="DIR", help="dir with GGUF files, referenced as hf/<name>")
    p.add_argument(
        "--local-dir",
        type=Path,
        metavar="DIR",
        help="fast-disk GGUF dir, referenced as local/<name> (default ./.models)",
    )
    p.add_argument("--dry-run", action="store_true", help="show what would change, write nothing")
    p.set_defaults(func=cmd_setup)

    sub.add_parser("doctor", help="check the setup and suggest fixes").set_defaults(func=cmd_doctor)
    sub.add_parser("list", help="list available models").set_defaults(func=cmd_list)
    sub.add_parser("show", help="show the selected model").set_defaults(func=cmd_show)

    p = sub.add_parser("use", help="select a model and write it to .env")
    p.add_argument(
        "model",
        help="qwen3:14b (Ollama; tag defaults to latest), hf/<name> or local/<name> "
        "(GGUF file; split models by base name)",
    )
    p.add_argument("--ngl", type=int, metavar="N", help="layers to offload to GPU (default: all)")
    p.add_argument(
        "--n-cpu-moe", type=int, metavar="N", help="keep MoE expert weights of the first N layers on CPU (999 = all)"
    )
    p.add_argument(
        "--no-repack",
        action="store_true",
        help="keep CPU-side weights mmap-backed (-nr); required for models larger than RAM",
    )
    p.add_argument("--load-mode", choices=LOAD_MODES, help="llama-server --load-mode ('mmap' for huge models)")
    p.add_argument("--no-warmup", action="store_true", help="skip the warmup pass that touches every weight")
    p.add_argument(
        "--ctx", type=int, metavar="N", help="context size (set-only: a plain 'use' keeps the current CTX_SIZE)"
    )
    p.add_argument(
        "--cache-type",
        choices=CACHE_TYPES,
        help="quantize the KV cache, K and V (q8_0 halves it; needs flash attention)",
    )
    p.add_argument(
        "--extra", default="", metavar="ARGS", help="extra llama-server args, e.g. --extra=--jinja (note the '=')"
    )
    p.set_defaults(func=cmd_use)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(format="warning: %(message)s", level=logging.WARNING)
    try:
        settings = Settings(find_project_dir())
        return args.func(settings, args)
    except (UserError, ProjectNotFoundError, OSError, EnvFileError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
