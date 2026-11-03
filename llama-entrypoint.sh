#!/bin/sh
# Entrypoint wrapper for llama-server. Exists because podman-compose interpolates
# ${VARS} in `command:` per-token after word-splitting, which breaks empty or
# multi-word values (e.g. LLAMA_EXTRA_ARGS="--mmproj /models/blobs/x").
# A shell handles those correctly.
set -eu
# No globbing when LLAMA_EXTRA_ARGS / TUNE_ARGS are word-split below.
# (Values are split on whitespace: arguments cannot contain spaces.)
set -f

# Empty device filters would hide every GPU; unset = all devices.
[ -n "${GGML_VK_VISIBLE_DEVICES:-}" ] || unset GGML_VK_VISIBLE_DEVICES
[ -n "${HIP_VISIBLE_DEVICES:-}" ] || unset HIP_VISIBLE_DEVICES

if [ -z "${MODEL_FILE:-}" ] && [ -z "${MODEL_BLOB:-}" ]; then
    echo "llama-entrypoint: no model selected - run 'modelctl use <model>' and recreate the container" >&2
    # Idle instead of exiting, so `restart: unless-stopped` does not loop.
    exec sleep infinity
fi

# Big-model / mmap tuning (all optional, managed by `modelctl use` flags).
# NO_REPACK=1 is the key switch for models larger than RAM: CPU weight
# repacking copies tensors into private buffers, which un-shares the mmap
# pages and forces the whole model to be resident. -nr keeps CPU-side
# weights file-backed so the OS pages them in from disk on demand.
TUNE_ARGS=""
if [ -n "${N_CPU_MOE:-}" ]; then
    TUNE_ARGS="$TUNE_ARGS --n-cpu-moe ${N_CPU_MOE}"
fi
if [ "${NO_REPACK:-}" = "1" ]; then
    TUNE_ARGS="$TUNE_ARGS --no-repack"
fi
if [ -n "${LOAD_MODE:-}" ]; then
    TUNE_ARGS="$TUNE_ARGS --load-mode ${LOAD_MODE}"
fi
if [ "${NO_WARMUP:-}" = "1" ]; then
    TUNE_ARGS="$TUNE_ARGS --no-warmup"
fi
# Quantized KV cache (both K and V); V-quantization needs flash attention,
# which defaults to auto and enables itself on RDNA3/Vulkan.
if [ -n "${CACHE_TYPE:-}" ]; then
    TUNE_ARGS="$TUNE_ARGS --cache-type-k ${CACHE_TYPE} --cache-type-v ${CACHE_TYPE}"
fi

# MODEL_FILE (any mounted path, e.g. /models/hf/foo.gguf) wins over the
# legacy Ollama-blob variable.
# TUNE_ARGS / LLAMA_EXTRA_ARGS are word-split on purpose.
# shellcheck disable=SC2086
exec /app/llama-server \
    -m "${MODEL_FILE:-/models/blobs/${MODEL_BLOB}}" \
    --alias "${MODEL_NAME:-default}" \
    --host 0.0.0.0 --port 8080 \
    -ngl "${NGL:-999}" \
    -c "${CTX_SIZE:-16384}" \
    $TUNE_ARGS \
    ${LLAMA_EXTRA_ARGS:-}
