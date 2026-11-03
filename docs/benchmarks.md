# Benchmarks (reference system)

These are measurements from a single reference system. Use them as orders of magnitude, not as
guarantees. Token rates are taken from llama-server's own timing output.

## Reference system

| Component | Spec |
|---|---|
| GPU | AMD Radeon RX 7900 XTX, 24 GiB VRAM (RDNA3), `vulkan` backend |
| CPU | AMD Ryzen 9 7950X3D (its Raphael iGPU shows up as Vulkan device 1; pinned with `GGML_VK_VISIBLE_DEVICES=0`) |
| RAM | 61 GiB usable |
| Disks | NVMe (repo dir, `./.models`) and SATA SSD (model archive) |
| Software | Fedora 44, Mesa 26.1.5 (RADV), Podman 5.8.4, podman-compose 1.6.0 |

## Results

### Full GPU offload: qwen3:14b

| Model | Size | Prompt eval | Generation |
|---|---|---|---|
| qwen3:14b (Q4_K_M, Ollama store) | 8.6 GiB | ~228 t/s | ~75 t/s |

### Long context: GLM-4.7-Flash at 128K

```bash
modelctl use hf/GLM-4.7-Flash-UD-Q4_K_XL --ctx 131072 --cache-type q8_0
```

- 21.5 GiB VRAM in total, and the whole model stays on the GPU. Generation runs at **~85 t/s**.
- GLM-4.7-Flash uses MLA, so its KV cache costs ~53 KiB/token at F16, compared with ~192 KiB for
  the GQA model Qwen3-235B. The `q8_0` cache halves both figures.
- The practical ceiling on this system is about 256K. 1M context is not viable because of the
  KV cache size and hours of prefill.

### Bigger than RAM+VRAM: Qwen3-235B via mmap

Qwen3-235B-A22B-Thinking-2507, UD-Q3_K_XL: 96.7 GiB in 3 parts, more than the 61 GiB RAM plus
24 GiB VRAM combined.

```bash
modelctl use local/Qwen3-235B-A22B-Thinking-2507-UD-Q3_K_XL \
    --n-cpu-moe 999 --no-repack --no-warmup --load-mode mmap --ctx 16384 --extra=--jinja
```

- Loads in ~63-74 s from NVMe and uses ~9.1 GiB of VRAM for the dense layers.
- About 57 GiB of experts stay in the page cache. The rest is read from disk for each token.
- Generation runs at **~0.6-0.9 t/s**. It is slow but coherent, and it works: a 235B reasoning
  model on a 24 GiB GPU.

### Disk speed for the mmap path: NVMe vs SATA SSD

Same model and flags as above, with a cold page cache for each run.

| | SATA SSD (`hf/`) | NVMe (`local/`) |
|---|---|---|
| Time to ready | 242 s | 74 s |
| Steady generation | 0.30 t/s | **0.91 t/s** |
| Disk read during generation | ~437 MiB/s (saturated) | ~1.7 GiB/s |

Each generated token reads about 2 GiB from disk (including readahead amplification), so
generation speed is limited purely by page-in bandwidth. Run big models from the fastest disk,
which is what `local/` is for.

Method: `drop_caches` was not available, so a cold cache came from the run order instead. The
SSD run went first. Its ~57 GiB of page-cache churn evicted the NVMe copy's pages, and then the
NVMe run followed.

## What fits in 24 GiB of VRAM

- Models up to about 30B at Q4_K_M fit fully, at about 17-18 GiB plus the KV cache. Examples:
  `glm-4.7-flash`, `qwen3.6:27b`, `gemma3:27b`.
- `dolphin-mixtral:8x7b` (24.6 GiB) and `llama4:scout` (62.8 GiB) do not fit fully. Offload them
  partially (`--n-cpu-moe N` or `--ngl N`) or use the mmap path, and expect a large slowdown.

## Contributing numbers

Results from other GPUs (NVIDIA, Intel, other AMD cards) are welcome. Please include the
hardware, driver and llama.cpp image tag, the model file and the exact `modelctl use` flags.
