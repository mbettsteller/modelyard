# Contributing

Thanks for helping out! Bug reports, docs fixes and new backends are all welcome.

## Dev setup

You need Python >= 3.11 and [Hatch](https://hatch.pypa.io/). Everything else is
managed by Hatch.

```sh
hatch run modelctl --help      # run the CLI from the source tree
hatch run modelctl doctor      # check your local stack
hatch test                     # run the tests (pytest)
hatch test --all               # ... on every Python version in the matrix
hatch test --cover             # ... with coverage
hatch fmt                      # lint + format (ruff); CI runs `hatch fmt --check`
```

CI additionally runs `shellcheck` on `llama-entrypoint.sh` and
`docker compose config` on `compose.yaml` merged with each overlay in
`backends/`. You can run the same locally:

```sh
docker compose --env-file .env.example -f compose.yaml -f backends/cuda.yaml config -q
```

## Design rules

- **Stdlib only.** `modelctl` has no runtime dependencies, so it runs on any
  machine with a Python 3.11+. Test-only helpers belong in `tests/`.
- **`.env` is written only by `modelctl`** (`setup` and `use`), through
  `modelctl.envfile`, which preserves comments and unknown keys. Never generate
  `.env` some other way, and never hard-code local paths in the code: defaults
  live in `modelctl.config.DEFAULTS` and must match the `${VAR:-default}`
  fallbacks in `compose.yaml`.
- **Model stores are read-only for us.** `modelctl` and the llama container never
  write into the Ollama store or the GGUF directories (llama mounts them `:ro`).
  Only the `ollama` service mounts `OLLAMA_STORE` read-write, so Open WebUI can
  pull and delete models.
- **Backends are compose overlays.** `compose.yaml` is the Vulkan stack;
  every other GPU backend is a small file in `backends/` that `modelctl setup`
  links to `compose.override.yaml`. Both podman-compose and docker compose
  merge that file automatically.
- **Rootless Podman first**, docker compose second. Test changes to compose
  files with both if you can.
- User-facing problems raise `UserError` with a message that says how to fix
  them; tracebacks are for bugs.
- Update `CHANGELOG.md` (`[Unreleased]`) and the README for anything users
  notice.

## Adding a backend

1. Add `backends/<name>.yaml` that overrides only what differs from
   `compose.yaml`: usually the default `image`
   (`${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-<flavour>}`) and the
   device access (`devices: !reset []` drops `/dev/dri`). See `cuda.yaml` and
   `cpu.yaml`.
2. Register it in `BACKENDS` in `src/modelctl/backends.py` (name + one-line
   description shown by `setup`).
3. If the hardware can be detected, teach `recommend_backend()` in
   `src/modelctl/hardware.py` to pick it, and add any prerequisite checks
   (device nodes, container toolkit) to `check_backend()` in
   `src/modelctl/doctor.py`.
4. Add tests for the detection and doctor checks, and list the backend in the
   README and in the `LLAMA_BACKEND` comment of `.env.example`.
5. Verify: `docker compose --env-file .env.example -f compose.yaml -f backends/<name>.yaml config`.
