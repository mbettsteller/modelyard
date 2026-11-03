# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [SemVer](https://semver.org/).

## [Unreleased]

## [1.0.0] - 2026-11-03

First public release.

### Added
- Compose stack: llama.cpp `llama-server` (OpenAI-compatible API) and Open WebUI, for rootless
  Podman (podman-compose) or docker compose. Ports bind to `BIND_ADDRESS` (default
  `127.0.0.1`). Images can be overridden with `LLAMA_IMAGE`, `WEBUI_IMAGE` and `OLLAMA_IMAGE`.
- GPU backends: Vulkan (`compose.yaml`, AMD/Intel/NVIDIA) plus the overlays
  `backends/{cuda,rocm,cpu}.yaml`. The selected overlay is symlinked to `compose.override.yaml`,
  which both compose tools merge automatically. A hand-written override is never touched.
- Three model sources, all mounted read-only and served in place without copies:
  - the Ollama store (`<name:tag>`); manifests are resolved to GGUF blobs, with `--mmproj`
    set automatically for vision models;
  - a GGUF directory (`hf/<name>`);
  - a fast local directory (`local/<name>`, `./.models`) for big mmap-streamed models.
- Multi-part GGUF support (`...-00001-of-00003.gguf`): listed and selected by base name, with
  a completeness check and the total size reported.
- `modelctl`, a stdlib-only Python CLI (`modelctl` or `python -m modelctl`):
  - `setup` detects GPUs (sysfs, `vulkaninfo`, `nvidia-smi`) and RAM, picks the backend
    (NVIDIA → `cuda`, AMD/Intel → `vulkan`, no GPU → `cpu`), pins discrete GPUs when an iGPU is
    present, reuses an existing `~/.ollama/models` store and creates the model directories.
    Flags: `--backend`, `--ollama-store`, `--hf-dir`, `--local-dir`, `--dry-run`. Re-running
    it is safe: detected values never overwrite existing keys.
  - `doctor` checks the container engine, GPU devices against the backend and overlay, the
    NVIDIA CDI spec, the model directories, the selected model (present, complete, GGUF, no
    Ollama-only architecture such as `glm4moelite`, not a symlink the container cannot follow),
    rough memory fit and server health. It prints a fix for each failed check and exits with
    status 1 on failures.
  - `list`, `use` and `show` select a model and write it to `.env`. `use` takes the tuning flags
    `--ctx`, `--cache-type`, `--ngl`, `--n-cpu-moe`, `--no-repack`, `--load-mode`,
    `--no-warmup` and `--extra`. `--ctx` is set-only, so a plain `use` keeps `CTX_SIZE`.
  - Settings resolve as shell > `.env` > defaults; default paths are relative to the project.
    `.env` updates keep comments and key order. `MODELCTL_PROJECT_DIR` locates the stack from
    anywhere.
- `llama-entrypoint.sh` builds the llama-server argv in a shell (podman-compose splits
  `command:` per token), drops empty device filters, and idles with a clear message when no
  model is selected.
- Big-model mmap path: with `--no-repack`, CPU-side expert weights stay mmap-backed, so models
  larger than RAM stream from disk on demand.
- Test suite (pytest through `hatch test`, Python 3.11-3.14), ruff through `hatch fmt`, GitHub
  Actions CI, issue and PR templates, and the MIT license.
- `docs/benchmarks.md` with reference-system measurements (RX 7900 XTX, 61 GiB RAM), including
  a 96.7 GiB Qwen3-235B MoE through the mmap path and GLM-4.7-Flash at 128K context.

[Unreleased]: https://github.com/mbettsteller/modelyard/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/mbettsteller/modelyard/releases/tag/v1.0.0
