# modelyard

**Local LLMs on any GPU.** A rootless-Podman compose stack for local LLM inference: [llama.cpp](https://github.com/ggml-org/llama.cpp)
`llama-server` on your GPU, [Open WebUI](https://github.com/open-webui/open-webui) as the chat
frontend, and Ollama for model management only. A small stdlib-only Python CLI, `modelctl`,
detects your hardware, picks the GPU backend and writes the model selection into `.env`.

Vulkan is the default backend: it runs on AMD and Intel GPUs with the stock Mesa drivers, no
ROCm install needed, and on RDNA3/4 its token generation is on par with or faster than ROCm.
NVIDIA (CUDA), ROCm and CPU-only are compose overlays.

## Architecture

```mermaid
flowchart TD
    browser([Browser]) -- ":3000" --> webui[Open WebUI]
    curl([curl / API clients]) -- ":8081" --> llama
    webui -- "OpenAI API (/v1)" --> llama["llama-server<br/>vulkan / cuda / rocm / cpu"]
    webui -- "Ollama API<br/>(list / pull / delete)" --> ollama["ollama<br/>CPU only, no host port"]
    llama -- "/dev/dri, NVIDIA CDI<br/>or /dev/kfd" --> gpu[(GPU)]
    llama -- read-only --> models
    ollama -- read-write --> models
    models[("models<br/>Ollama store (blobs = GGUF)<br/>./models/gguf (hf/), ./.models (local/)")]
```

- Ollama model blobs are plain GGUF files. `modelctl` resolves `name:tag` to the blob through the
  Ollama manifests, so llama.cpp serves them in place, with no copies or conversion.
- `compose.yaml` is the Vulkan stack. `modelctl setup` links `compose.override.yaml` to an overlay
  in `backends/`; podman-compose and docker compose merge it automatically.
- Both published ports bind to `127.0.0.1` by default.

## Features

- One command to configure the stack for your GPU: hardware detection, backend choice, iGPU
  exclusion and reuse of an existing Ollama store (`modelctl setup`).
- `modelctl doctor` checks the setup and prints a concrete fix for each problem it finds.
- Serves models from an Ollama store, plain GGUF directories and split GGUFs
  (`-00001-of-0000N`); vision models pulled through Ollama get `--mmproj` set automatically.
- Runs models bigger than RAM+VRAM by streaming MoE experts through mmap.
- Long context with a quantized KV cache.
- Open WebUI's "Manage Models" dialog pulls into the same store through the bundled Ollama.

## Requirements

- Linux with a GPU driver for your backend (see below), or no GPU for the CPU backend.
- Rootless **Podman** with **podman-compose** 1.1 or later (tested with 5.8 / 1.6), or **Docker**
  with **compose v2.24** or later. The overlays use the `!reset` tag, which needs these versions.
- Python 3.11 or later for `modelctl`, run through [hatch](https://hatch.pypa.io/) (recommended),
  pipx or uv. `modelctl` has no third-party dependencies.

| Backend | Host requirements |
|---|---|
| `vulkan` | Mesa with RADV (AMD) or ANV (Intel), so `/dev/dri` exists. `vulkaninfo` (vulkan-tools) helps `setup` tell discrete from integrated GPUs. |
| `cuda` | NVIDIA driver plus [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/). Rootless Podman also needs a CDI spec: `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`. |
| `rocm` | amdgpu kernel driver with `/dev/kfd` and `/dev/dri`, and a ROCm-supported GPU. Experimental: on RDNA, Vulkan is usually just as fast. |
| `cpu` | Nothing extra. Expect a few tokens/s on small quantized models. |

## Quickstart

```bash
git clone https://github.com/mbettsteller/modelyard.git && cd modelyard

hatch run modelctl setup     # detect GPU, pick backend, write .env, create model dirs
hatch run modelctl doctor    # check drivers, container engine, model dirs

# Get a model: drop GGUF files into ./models/gguf (referenced as hf/<name>),
# or reuse Ollama models (setup finds ~/.ollama/models automatically).
hatch run modelctl list
hatch run modelctl use qwen3:14b          # or: hf/<file-without-.gguf>

podman-compose up -d                      # or: docker compose up -d
```

- Open WebUI: <http://localhost:3000>. The first account you create becomes the admin.
- llama.cpp: <http://localhost:8081>, with an OpenAI-compatible `/v1` API and its own web UI.

Open WebUI and Ollama are optional. `podman-compose up -d llama` starts only llama-server; you
then chat in its built-in web UI or connect any OpenAI-compatible client. Without the bundled
Ollama you cannot pull models from the browser: put GGUF files in `./models/gguf` or pull with a
host Ollama instead. Open WebUI is not MIT-licensed: it uses the
[Open WebUI License](https://github.com/open-webui/open-webui/blob/main/LICENSE) (BSD-3 plus a
branding clause): deployments with more than 50 end users in any rolling 30-day period must not
alter or remove the Open WebUI branding without written permission or an enterprise license.
modelyard only references the unmodified upstream image and does not redistribute it.

To switch models, run `hatch run modelctl use <model>` and then
`podman-compose up -d --force-recreate llama`. llama-server serves one model at a time.
`podman-compose down` stops everything and frees VRAM right away.

Without hatch, any of these also works from the repo root:
`pipx install -e .`, `uv tool install -e .` or `PYTHONPATH=src python3 -m modelctl ...`.
`modelctl` finds the stack by looking in the current directory and its parents, then in the
checkout it was installed from. `MODELCTL_PROJECT_DIR` overrides the search.

## GPU backends

| Backend | Overlay | Default image | Select with |
|---|---|---|---|
| `vulkan` | *(none, it is `compose.yaml`)* | `ghcr.io/ggml-org/llama.cpp:server-vulkan` | `modelctl setup --backend vulkan` |
| `cuda` | `backends/cuda.yaml` | `ghcr.io/ggml-org/llama.cpp:server-cuda` | `modelctl setup --backend cuda` |
| `rocm` | `backends/rocm.yaml` | `ghcr.io/ggml-org/llama.cpp:server-rocm` | `modelctl setup --backend rocm` |
| `cpu` | `backends/cpu.yaml` | `ghcr.io/ggml-org/llama.cpp:server` | `modelctl setup --backend cpu` |

`setup` recommends `cuda` when it finds an NVIDIA GPU, `vulkan` for AMD or Intel, and `cpu`
otherwise. `--backend` stores `LLAMA_BACKEND` in `.env` and repoints the `compose.override.yaml`
symlink. Recreate the container afterwards with `podman-compose up -d --force-recreate llama`.
`LLAMA_IMAGE` replaces the image for any backend, for example to pin a llama.cpp build.

`modelctl` never touches a `compose.override.yaml` that you wrote yourself. To skip the symlink
entirely, pass the files by hand with `podman-compose -f compose.yaml -f backends/cuda.yaml up -d`,
or set `COMPOSE_FILE=compose.yaml:backends/cuda.yaml` in the shell (podman-compose only reads it
from the shell, not from `.env`). `doctor` then checks `COMPOSE_FILE` instead of the symlink. Keep
`LLAMA_BACKEND` in step with your choice, because `doctor` reports any mismatch.

## modelctl reference

Run it as `hatch run modelctl <command>`. Every command accepts `-h`.

### `setup`

Detects GPUs (from sysfs, `vulkaninfo --summary` and `nvidia-smi`, without root) and RAM. It then
writes `LLAMA_BACKEND` and the model directories to `.env`, links the backend overlay and creates
any missing model directories. You can re-run it safely: explicit flags always win, and detected
values only fill keys that `.env` does not have yet.

| Flag | Effect |
|---|---|
| `--backend {vulkan,cuda,rocm,cpu}` | Override the detected backend |
| `--ollama-store DIR` | Ollama models dir (contains `blobs/` and `manifests/`). Auto-set to `~/.ollama/models` if that exists |
| `--hf-dir DIR` | GGUF directory for `hf/<name>` refs |
| `--local-dir DIR` | Fast-disk GGUF directory for `local/<name>` refs |
| `--dry-run` | Show what would change, write nothing |

With Vulkan, when both a discrete and an integrated GPU are present, `setup` sets
`GGML_VK_VISIBLE_DEVICES` to the discrete GPUs. Otherwise llama.cpp would also split layers
onto the iGPU, which shares system-RAM bandwidth.

### `doctor`

Checks `.env`, the container engine and compose command, GPU devices against the backend and
overlay, the NVIDIA CDI spec (cuda), the model directories, and whether the selected model
exists, is complete and is GGUF. It gives rough memory-fit advice (weights only, no KV cache) and
reports llama-server health on `127.0.0.1:$LLAMA_PORT`. It exits with status 1 if any check
fails.

### `list`

Lists all models from the three sources with parameter count, quantization, size and source.
Split GGUFs appear once, under their base name.

### `use <model>`

Validates the model (GGUF magic, all split parts present) and writes `MODEL_*` plus the tuning
keys to `.env`. Apply the change with `podman-compose up -d --force-recreate llama`.

| Flag | `.env` key | llama-server arg | Meaning |
|---|---|---|---|
| `--ngl N` | `NGL` | `-ngl` | Layers offloaded to GPU (default 999 = all) |
| `--n-cpu-moe N` | `N_CPU_MOE` | `--n-cpu-moe` | Keep MoE expert weights of the first N layers on CPU (999 = all) |
| `--no-repack` | `NO_REPACK` | `-nr` | Keep CPU-side weights mmap-backed |
| `--load-mode M` | `LOAD_MODE` | `--load-mode` | `auto`, `none`, `mmap`, `mlock`, `mmap+mlock` or `dio` |
| `--no-warmup` | `NO_WARMUP` | `--no-warmup` | Skip the warmup pass that touches every weight |
| `--cache-type T` | `CACHE_TYPE` | `-ctk T -ctv T` | Quantized KV cache (`q8_0` halves it) |
| `--ctx N` | `CTX_SIZE` | `-c` | Context size (**set-only**, see below) |
| `--extra=ARGS` | `LLAMA_EXTRA_ARGS` | *(verbatim)* | For example `--extra=--jinja`. The `=` is required for values that start with `-`. Arguments are split on whitespace, so a single argument cannot contain spaces |

Every `use` resets all tuning keys, so settings for one model never carry over to the next.
The exception is `CTX_SIZE`: `--ctx` sets it, and a plain `use` leaves it unchanged, so you can
also edit it by hand.

For GGUF-file vision models, pass the projector yourself:
`--extra="--mmproj /models/hf/<mmproj-file>.gguf"`.

### `show`

Prints the selected model, its host path, the backend and any active tuning keys.

## Model sources

| Ref | `.env` key | Default dir | Container mount | Typical use |
|---|---|---|---|---|
| `name:tag` | `OLLAMA_STORE` | `./models/ollama` | `/models/blobs` | Models pulled through Ollama (`:latest` if no tag is given) |
| `hf/<name>` | `HF_MODELS_DIR` | `./models/gguf` | `/models/hf` | GGUF downloads, for example from Hugging Face |
| `local/<name>` | `LOCAL_MODELS_DIR` | `./.models` | `/models/local` | Copies on your fastest disk, for mmap-streamed big models |

llama-server mounts all three read-only, and `modelctl` only reads them. The `ollama` service
writes into `OLLAMA_STORE` when you pull or delete models from Open WebUI. Reference split GGUFs
(`...-00001-of-00003.gguf`) by their base name. `use` checks that every part is present and
points llama-server at the first one.

## Big models via mmap

You can serve models larger than RAM+VRAM. Keep the MoE expert weights on the CPU side and
mmap-backed, and the kernel pages the hot experts in from disk on demand. Two things normally
prevent this:

- **Repacking.** llama.cpp copies CPU weights into private, optimized buffers. This un-shares
  the mmap pages and forces the whole model to stay resident. `-nr` (`--no-repack`) keeps them
  file-backed.
- **Warmup.** The startup warmup touches every weight. `--no-warmup` skips it.

```bash
hatch run modelctl use local/Qwen3-235B-A22B-Thinking-2507-UD-Q3_K_XL \
    --n-cpu-moe 999 --no-repack --no-warmup --load-mode mmap --ctx 16384 --extra=--jinja
podman-compose up -d --force-recreate llama
```

Token generation is limited by page-in bandwidth on cache misses, so put these models on your
fastest disk (`local/`). On the reference system, NVMe is about 3x faster than a SATA SSD: a
97 GiB model generates at 0.9 t/s instead of 0.3 t/s
([benchmarks](docs/benchmarks.md)).

## Long context

The KV cache sets the limit. Per token it costs `2 x kv_heads x head_dim x layers x bytes_per_element`.
That is about 192 KiB at F16 for a GQA model like Qwen3-235B, but only about 53 KiB for an
MLA-architecture model like GLM-4.7-Flash. `--cache-type q8_0` halves the cost. V-cache
quantization needs flash attention, which llama-server enables automatically (`-fa auto`) where
supported. For example, 128K context on GLM-4.7-Flash fits in 24 GiB of VRAM:

```bash
hatch run modelctl use hf/GLM-4.7-Flash-UD-Q4_K_XL --ctx 131072 --cache-type q8_0
```

You can have a big model *or* a big context, but not both. Prefill touches nearly every expert
per batch, and the KV cache competes with the mmap'd experts for the same RAM.

## Configuration (`.env`)

`modelctl setup` and `modelctl use` create and update `.env`, starting from `.env.example`.
They keep its comments and key order. Shell variables override `.env`, both for compose and for
`modelctl`, which is handy for one-off runs. Relative paths are relative to the repo directory.
Use absolute paths for everything outside it.

| Key | Default | Meaning |
|---|---|---|
| `LLAMA_BACKEND` | *(empty = `vulkan`)* | `vulkan`, `cuda`, `rocm` or `cpu`; set by `setup` |
| `GGML_VK_VISIBLE_DEVICES` | *(empty = all)* | Comma-separated Vulkan device indices; set by `setup` |
| `OLLAMA_STORE` | `./models/ollama` | Ollama store (`blobs/`, `manifests/`) |
| `HF_MODELS_DIR` | `./models/gguf` | GGUF dir for `hf/<name>` |
| `LOCAL_MODELS_DIR` | `./.models` | Fast-disk GGUF dir for `local/<name>` |
| `MODEL_NAME` | *(empty)* | Selected model; also the API model alias. Set by `use` |
| `MODEL_BLOB` | *(empty)* | Ollama blob of the selected model; set by `use` |
| `MODEL_FILE` | *(empty)* | Container path of the selected GGUF file; set by `use` |
| `LLAMA_EXTRA_ARGS` | *(empty)* | Extra llama-server args (`--mmproj ...`, `--jinja`); set by `use` |
| `CTX_SIZE` | `16384` | Context window in tokens |
| `NGL` | *(empty = 999)* | GPU layers; reset by `use` |
| `N_CPU_MOE` | *(empty)* | `--n-cpu-moe`; reset by `use` |
| `NO_REPACK` | *(empty)* | `1` adds `-nr`; reset by `use` |
| `LOAD_MODE` | *(empty)* | `--load-mode`; reset by `use` |
| `NO_WARMUP` | *(empty)* | `1` adds `--no-warmup`; reset by `use` |
| `CACHE_TYPE` | *(empty = f16)* | KV cache type for K and V; reset by `use` |
| `BIND_ADDRESS` | `127.0.0.1` | Host address both ports bind to |
| `LLAMA_PORT` | `8081` | Host port of llama-server |
| `WEBUI_PORT` | `3000` | Host port of Open WebUI |
| `LLAMA_IMAGE` | *(per backend)* | Override the llama.cpp image |
| `WEBUI_IMAGE` | `ghcr.io/open-webui/open-webui:main` | Override the Open WebUI image |
| `OLLAMA_IMAGE` | `docker.io/ollama/ollama:latest` | Override the Ollama image |

`MODELCTL_PROJECT_DIR` is a shell-only variable that tells `modelctl` where the stack lives.

## Security

- By default, both ports bind to `127.0.0.1`, so nothing is reachable from the network.
- llama-server has **no authentication**. Open WebUI has accounts, and the first one to sign up
  becomes the admin. Set `BIND_ADDRESS=0.0.0.0` only on a trusted network. For anything wider,
  put a reverse proxy with TLS and authentication in front.
- The Ollama service publishes no port and is reachable only from Open WebUI on the compose
  network.
- The llama container mounts the model directories read-only. Both model-facing containers run
  with `label=disable` (see Troubleshooting).
- To report a vulnerability, see [SECURITY.md](SECURITY.md).

## Troubleshooting

- **Start with `hatch run modelctl doctor`.** It catches most misconfigurations and prints the
  fix.
- **The llama container exits right away with code 64.** No model is selected. Run
  `modelctl use <model>` and recreate the container.
- **SELinux.** The containers run with `security_opt: label=disable` instead of `:z` volume
  flags. Relabeling would rewrite the SELinux context of a possibly huge model store that other
  tools such as Ollama share. Rootless containers with read-only mounts keep the exposure small.
- **Why an entrypoint script?** podman-compose interpolates `${VAR}` in `command:` per token
  *after* word-splitting. Empty or multi-word values then produce a broken argv, and an empty
  string argument makes llama-server exit with `invalid argument`. `llama-entrypoint.sh` builds
  the argv in a shell instead.
- **Open WebUI ignores changed connection settings.** `OPENAI_API_BASE_URL`, `OLLAMA_BASE_URL`
  and `ENABLE_OLLAMA_API` only take effect on a fresh `openwebui-data` volume. After that, the
  values live in `webui.db`. Change them under Admin Settings > Connections.
- **Slow on a machine with an integrated GPU.** Check `vulkaninfo --summary` for the device order
  and pin the discrete GPU with `GGML_VK_VISIBLE_DEVICES=0` (or re-run `setup`). An empty value
  means all devices: the entrypoint unsets it, because an empty value would hide every device.
- **AMD/Intel: llama.cpp falls back to CPU under rootless Podman.** Some distros (Debian,
  Ubuntu) make `/dev/dri/renderD*` accessible to the `render` group only, and rootless Podman
  drops supplementary groups. `doctor` warns about this. Fix: add `group_add: [keep-groups]` to the
  `llama` service in a hand-written `compose.override.yaml` (Podman only).
- **Container idles with "no model selected".** Run `modelctl use <model>`, then
  `podman-compose up -d --force-recreate llama`.
- **`unknown model architecture` in the llama logs.** Some Ollama models use Ollama-only
  architectures (e.g. `glm4moelite`). `doctor` flags known cases; use an upstream GGUF via `hf/`.
- **NVIDIA: the container cannot see the GPU.** Rootless Podman needs the CDI spec:
  `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`, then check with
  `podman run --rm --device nvidia.com/gpu=all ubuntu nvidia-smi -L`. Regenerate the spec after
  each driver update.
- **The model doesn't fit.** Weights plus KV cache must fit in VRAM for full offload. Partially
  offload with `--ngl N` (dense models) or `--n-cpu-moe N` (MoE), or shrink `--ctx`. See
  [benchmarks](docs/benchmarks.md) for sizes that fit in 24 GiB.

## Development

```bash
hatch test          # pytest; `hatch test --all` runs Python 3.11-3.14
hatch fmt           # ruff lint + format
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Changes are recorded in [CHANGELOG.md](CHANGELOG.md).
[CLAUDE.md](CLAUDE.md) holds the project rules for AI coding agents (Claude Code); personal
notes go in a gitignored `CLAUDE.local.md`.

## Ideas

Not planned yet, but up for discussion (open an issue if you want one):

- llama-swap for automatic multi-model switching behind one endpoint
- systemd user units (`podman-compose systemd` or quadlets) for boot-time start
- Optional AnythingLLM service as an alternative RAG frontend
- `modelctl bench`: a quick tokens/s A/B comparison across models

## License

[MIT](LICENSE) © Markus Bettsteller. Developed with the help of
[Claude Code](https://claude.com/claude-code); every change is reviewed by the maintainer.
