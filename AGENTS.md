# modelyard — instructions for AI coding agents

Compose stack (llama.cpp server with Vulkan/CUDA/ROCm/CPU backends + Open WebUI + Ollama for
model management) plus `modelctl`, a stdlib-only Python CLI. User docs: README.md;
contributor docs: CONTRIBUTING.md; history: CHANGELOG.md. Personal, machine-specific notes
belong in a gitignored `CLAUDE.local.md`, never in this file.

## Layout
- `src/modelctl/`: `cli` (setup | doctor | list | use | show), `config` (Settings: shell > .env >
  DEFAULTS, paths relative to the project dir), `envfile` (comment-preserving .env I/O),
  `models` (Ollama manifests, GGUF files, split parts, architecture), `hardware` (sysfs,
  vulkaninfo, nvidia-smi), `backends` (compose.override.yaml symlink), `doctor` (checks).
- `compose.yaml` is the Vulkan base; `backends/{cuda,rocm,cpu}.yaml` are overlays.
  `llama-entrypoint.sh` builds the llama-server argv (podman-compose splits `command:` per token).

## Rules
- Python stays stdlib-only, Python >= 3.11. No new runtime dependencies.
- `.env` is written only through `modelctl` (`setup`, `use`). Never hard-code local paths;
  defaults live in `config.DEFAULTS` and must match the `${VAR:-default}` fallbacks in compose.yaml.
- Model stores are read-only for modelctl and the llama container.
- A new GPU backend = one overlay file in `backends/` + an entry in `backends.BACKENDS` +
  detection in `hardware.recommend_backend` + doctor checks + tests.
- Every behaviour change needs a test (`tests/`, pytest via `hatch test`) and a CHANGELOG entry.
- Before finishing: `hatch test` and `hatch fmt` must pass; `shellcheck llama-entrypoint.sh`
  must be clean; compose overlays must pass `docker compose -f compose.yaml -f backends/X.yaml config -q`.

## Behaviour to preserve
- `use` resets all tuning keys except `CTX_SIZE` (set-only).
- `setup` is idempotent: explicit flags win, detected values only fill unset keys, and a
  hand-written compose.override.yaml is never touched.
- Ports bind to `BIND_ADDRESS` (default 127.0.0.1); llama-server has no authentication.
