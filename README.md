# DeepSeek V4.1 Flash 1214 on 4x RTX PRO 6000 Blackwell Max-Q with NVIDIA Hyperflare: 4,921 tok/s at C=64, 846 tok/s at C=1, flat 693 tok/s at 128K ctx

Running [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on four PCIe 5.0 RTX PRO 6000 Blackwell Max-Q cards (stock 325 W power cap, no NVLink) with **NVIDIA Hyperflare ("Flare")** and our self-compiled, Ed25519-signed **`gb202-tp4` SM120 core** ([`PureTensorAI/DeepSeek-V4.1-Flash-1214-FLARE`](https://huggingface.co/PureTensorAI/DeepSeek-V4.1-Flash-1214-FLARE)) reaches:

- **Verified `benchmaxxing.io` runs (`bmx-suite-1`, `-13G` / 5.24M VRAM KV, RAM Engram, 64 GiB host prefix cache):**
  - **Production stock clocks (`+0 / +0 MHz`, auto fans):** [`7bdbujvvpsHc`](https://benchmaxxing.io/run/7bdbujvvpsHc) -> **4,611 tok/s** at `c64`, **686 tok/s** at `c1`, **2,047** at `c8`, **2,799** at `c16`, **3,741** at `c32`, **801** at `ctx32k`, **265** at `ctx128k`.
  - **Tuned + stepped NVML clock offsets (`+400 core / +3000 mem`, 325 W stock cap, 100% fans, 0 Xids):** [`go69MTHAPZpt`](https://benchmaxxing.io/run/go69MTHAPZpt) -> **4,921 tok/s** at `c64` (70,400 tokens in 14.3 s), **846 tok/s** at `c1` (1,100 tokens in 1.3 s), **2,138** at `c8`, **2,923** at `c16`, **3,885** at `c32`, **816** at `ctx32k`, **307** at `ctx128k`.
- **Single-stream long-context scaling (`lmx_bench`, median of 5, `--no-think`):** completely flat from 217 tokens to 129K tokens (**608 -> 621 -> 614 tok/s** stock, **60.8K tok/s** cold prefill; **669 -> 699 -> 693 tok/s** OC, **64.0K tok/s** cold prefill), plus **63.0K / 67.1K tok/s** cold prefill at 145K tokens and **742 tok/s** sustained (**825 tok/s** 1 s peak OC) on a 48K live coding task.
- **Concurrent 128K cold-prefill TTFT (stock clocks, exact 131,075 prompt tokens, 0% prefix reuse, 0 errors, 0 Xids):** p95 scales cleanly from **2.17 s** (`c=1`) -> **4.42 s** (`c=2`) -> **8.93 s** (`c=4`) -> **17.71 s** (`c=8`) -> **35.24 s** (`c=16`) -> **71.56 s** (`c=32`) at **51.6K to 57.5K tok/s** aggregate prefill; warm multi-turn 128K follow-ups hit **56 ms TTFT** from VRAM prefix cache.

We compiled and autotuned the `gb202-tp4` SM120 core ourselves directly from DeepSeek's official `1214` release using NVIDIA's open-source [hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) and [hyperflare-recipes](https://github.com/NVIDIA/hyperflare-recipes) (Ignition AOT compiler), autotuning all 2,281 SM120 kernels (22,904 candidates measured, 0 rejected) and capturing all 144 CUDA graphs per rank (576 total). Warm thanks to **DeepSeek** for releasing the MIT-licensed `DeepSeek-V4.1-Flash-1214` weights and to **NVIDIA** for building and open-sourcing Hyperflare and Ignition.

## Quick Start

```bash
./build.sh                  # clones NVIDIA/hyperflare-inference (2b4676d), applies patches/flare-main-20261214.patch, builds flare
./download.sh               # downloads PureTensorAI/DeepSeek-V4.1-Flash-1214-FLARE (gb202 TP4 core, ~483 GiB)
./serve.sh prod             # serves on 127.0.0.1:8000 (stock clocks, 64 slots, 1M context, RAM Engram, -13G reserve)
```

For the `C=64` throughput scheduler tuning (`--mtp-adaptive-verification-alpha 0.35 --scheduler-checkpoint-extra-work-fraction 0`):

```bash
./serve.sh bench
```

Unmodified upstream `flare v0.7.4` and `flare main` also serve the signed [`PureTensorAI/DeepSeek-V4.1-Flash-1214-FLARE`](https://huggingface.co/PureTensorAI/DeepSeek-V4.1-Flash-1214-FLARE) core directly (live-verified on both binaries: 25.1 s cold boot on `v0.7.4`, 27.8 s with RAM Engram + 64 GiB prefix cache on `main`).

## Verified Results

All benchmarks below were measured on an isolated loopback port (zero background traffic), cold cache-busted prompts, thinking off, `CUDA_DEVICE_MAX_CONNECTIONS=32`, RAM Engram (188.8 GiB), and 64 GiB host prefix cache.

### Concurrent & Real-Codebase Suite (`bmx-suite-1`, T=0.01)

Public verified run pages on [benchmaxxing.io](https://benchmaxxing.io) (`--memory-limit=-13G`, 5.24M VRAM KV, RAM Engram, 64 GiB host prefix cache):

| Scene | Verified Stock ([`7bdbujvvpsHc`](https://benchmaxxing.io/run/7bdbujvvpsHc)) | Verified Tuned + NVML OC ([`go69MTHAPZpt`](https://benchmaxxing.io/run/go69MTHAPZpt)) | Isolated Local Stock (`alpha=0.35`, `-13G`) | Isolated Local OC (`+400/+3000`, `-2G`, 18.52M KV) |
| - | -: | -: | -: | -: |
| **`c1`** (1 agent, 1,100 tok) | **686 tok/s** (1.6 s) | **846 tok/s** (1.3 s) | 691 tok/s | 715 tok/s |
| **`c8`** (8 agents, 8,800 tok) | **2,047 tok/s** (4.3 s) | **2,138 tok/s** (4.1 s) | 1,825 tok/s | 1,910 tok/s |
| **`c16`** (16 agents, 17,600 tok) | **2,799 tok/s** (6.3 s) | **2,923 tok/s** (6.0 s) | 2,619 tok/s | 2,695 tok/s |
| **`c32`** (32 agents, 35,200 tok) | **3,741 tok/s** (9.4 s) | **3,885 tok/s** (9.1 s) | 3,706 tok/s | 3,822 tok/s |
| **`c64`** (64 agents, 70,400 tok) | **4,611 tok/s** (15.3 s) | **4,921 tok/s** (14.3 s) | 4,666 tok/s | 4,861 tok/s |
| **`ctx32k`** (16 x 32K ctx) | **801 tok/s** (18.0 s) | **816 tok/s** (17.6 s) | 841 tok/s | 882 tok/s |
| **`ctx128k`** (1 x 125K ctx) | **265 tok/s** (4.9 s) | **307 tok/s** (4.9 s) | 288 tok/s | 311 tok/s |

### Concurrent 128K Cold-Prefill TTFT (Stock Clocks, 131,075 Prompt Tokens, 0% Prefix Reuse)

Measured on isolated loopback (`--memory-limit=82G`, 5.37M VRAM KV tokens, stock `+0/+0 MHz`, 325 W cap, closed-loop worker concurrency `c`, `max_tokens=128`, 0 errors, 0 Xids):

| Concurrency (`c`) | Requests (`N`) | TTFT p50 | TTFT p95 | TTFT max | Aggregate Prefill |
| -: | -: | -: | -: | -: | -: |
| 1 | 20 | 2.15 s | **2.17 s** | 2.17 s | 51.6K tok/s |
| 2 | 20 | 3.82 s | **4.42 s** | 4.46 s | 52.3K tok/s |
| 4 | 20 | 7.80 s | **8.93 s** | 9.08 s | 53.6K tok/s |
| 8 | 24 | 16.13 s | **17.71 s** | 18.12 s | 55.3K tok/s |
| 16 | 32 | 33.13 s | **35.24 s** | 35.78 s | 56.9K tok/s |
| 32 | 32 | 65.91 s | **71.56 s** | 72.49 s | 57.5K tok/s |

Warm multi-turn 128K follow-ups (130,992 / 131,004 cached tokens in VRAM) hit **56 ms TTFT**. Note: aggregate prefill scales from 51.6K to 57.5K tok/s (~24 to 26 cold 128K requests/min across the box), keeping p95/p50 tightly bounded (1.06x to 1.15x) with zero tail blowup up to `c=32`.

### Single-Stream Long-Context Scaling (`lmx_bench.py`, median of 5 runs, `--no-think`)

| Case | Prompt Tokens | Stock Decode (peak) | Stock Prefill / TTFT | OC Decode (peak) | OC Prefill / TTFT |
| - | -: | -: | -: | -: | -: |
| `code-v1` | 217 | **607.6 tok/s** (630.9) | 5.2K tok/s / 41.4 ms | **668.5 tok/s** (725.0) | 5.4K tok/s / 40.3 ms |
| `long-2.7k` | 1,837 | **609.8 tok/s** (634.5) | 26.9K tok/s / 68.3 ms | **664.4 tok/s** (705.0) | 27.9K tok/s / 65.8 ms |
| `fraser-webhook` | 2,675 | **631.9 tok/s** (657.0) | 29.5K tok/s / 90.7 ms | **677.5 tok/s** (706.9) | 30.7K tok/s / 87.1 ms |
| `reasoning-v1` | 270 | **345.7 tok/s** (376.1) | 6.5K tok/s / 42.1 ms | **402.6 tok/s** (409.4) | 6.6K tok/s / 41.1 ms |
| `L32K` | 32,243 | **620.7 tok/s** (654.7) | **58.5K tok/s** / 0.55 s | **698.7 tok/s** (731.9) | **64.9K tok/s** / 0.50 s |
| `L128K` | 128,872 | **613.5 tok/s** (647.8) | **60.8K tok/s** / 2.12 s | **692.6 tok/s** (707.4) | **64.0K tok/s** / 2.01 s |

### Real-Task 48K Live Coding Stream & 145K Cold Prefill

- **48K context live coding task** (5,796 lines of Python `asyncio`, 47,985 prompt tokens, 1,600 output tokens):
  - Stock (`+0 / +0`): **59,292 tok/s** cold prefill (0.81 s TTFT), **741.6 tok/s** sustained decode (**789.1 tok/s** 1 s peak, 539.3 tok/s end-to-end).
  - OC (`+400 / +3000`): **62,808 tok/s** cold prefill (0.76 s TTFT), **738.5 tok/s** sustained decode (**824.7 tok/s** 1 s peak, 545.8 tok/s end-to-end).
- **145K cold prefill spot check** (145,620 prompt tokens, 0 cached):
  - Stock (`+0 / +0`): **62,995 tok/s** (2.31 s TTFT).
  - OC (`+400 / +3000`): **67,116 tok/s** (2.17 s TTFT).

### Live Functional Verification (8/8 Passed)

Verified against the live signed `1214` core on `flare main`:
1. `/v1/models` health and served alias
2. Math (`17 * 23 = 391`) with `T=0` clamped to `0.01` and default thinking off
3. `chat_template_kwargs.thinking: true` reasoning alias
4. Anthropic `/v1/messages` compatibility without `anthropic-version` header
5. Parallel tool calling (4 simultaneous calls in 206 ms)
6. Strict `json_schema` structured outputs (105 ms)
7. Multimodal PNG vision inference (75 ms)
8. 80.5K-token cold prefill (**65,578 tok/s**) with exact needle retrieval

## Building the Core From Scratch

To reproduce our `PureTensorAI/DeepSeek-V4.1-Flash-1214-FLARE` `gb202-tp4` core from official `deepseek-ai/DeepSeek-V4.1-Flash-1214` weights:

1. Install NVIDIA `hyperflare-inference` (`2b4676d`), `hyperflare-recipes` (`07fa087d23`), `flashinfer-python 0.7.3`, `liburing-dev`, and `protobuf-compiler`.
2. Ensure `ulimit -l unlimited` (`prlimit --memlock=unlimited --nofile=1048576 --stack=67108864`) for `b12x` `io_uring` shard loading, and set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
3. Note on 96 GB GPUs during SM120 `gemm.wo_projection` autotuning: wrap the benchmark fixture allocations in `hyperflare_recipes/components/attention_output.py` with `benchmark_resource(session, ...)` so candidate preparation reuses buffers instead of allocating 50 copies simultaneously (~3 GiB free VRAM/card throughout all 2,281 kernels).
4. Run `ignition export` with the exact flags in our HF model card (takes ~60 to 75 minutes end-to-end on 4x RTX PRO 6000 Max-Q).

## What `patches/flare-main-20261214.patch` Changes

Three opt-in environment variables on top of upstream `NVIDIA/hyperflare-inference` (`2b4676d`, leaving signed cores untouched):

- `FLARE_SPIKE_TEMPERATURE_RANGE=0.01,2.0`: widens request temperature range; requests for `0` clamp to `0.01`.
- `FLARE_SPIKE_DEFAULT_THINKING=off`: defaults bare requests to thinking off and aliases boolean `chat_template_kwargs.thinking` to `enable_thinking`.
- `FLARE_SPIKE_ANTHROPIC_VERSION_OPTIONAL=1`: accepts missing `anthropic-version` header on `/v1/messages` as `2023-06-01` while still rejecting invalid versions.

## Host Settings & Safety Caveats

Workstation hardware: AMD Ryzen Threadripper PRO 9975WX (32 cores), 512 GiB DDR5, 4x NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GiB GDDR7, 325 W) on PCIe 5.0 x16 (no NVLink), Ubuntu 26.04.1 LTS, NVIDIA driver 620.70.10.

1. Kernel command line: `amd_iommu=off iommu=off`
2. Copy `host/nvidia-p2p.conf` and `host/nvidia-ro.conf` to `/etc/modprobe.d/`, run `sudo update-initramfs -u`, and reboot. **PCIe Relaxed Ordering (`NVreg_EnablePCIERelaxedOrderingMode=1`) is mandatory on PCIe TP4.**
3. **Serve production at stock clocks (`+0 / +0 MHz`, auto fans).** The `+400 / +3000` run is a benchmark configuration with GPU fans at 100%, reset immediately afterward.
4. **Never combine `nvidia-smi -lgc` minimum-clock locks with positive NVML core V/F offsets.** Stacking `-lgc` on top of positive core offsets can halt GPU 0's PMU (`NVRM: Xid 62`) on a desktop-hosting card and require a cold power cycle. Use `oc.py` alone, step smoothly, verify 0 Xids in `dmesg`, and reset on exit.
5. **Temperature 0 is clamped to `0.01`**, so outputs are near-greedy rather than bit-deterministic.
6. **Co-resident VRAM limit trap:** `--memory-limit=-13G` reserves 13 GiB of *remaining* free VRAM, so restarting Flare while another resident process (e.g. a 10.8 GiB/card embedding pool) is already loaded leaves less than the 76.08 GiB static footprint and fails startup. Use an occupied-size cap (`--memory-limit=82G`, giving 5.37M VRAM KV tokens) on shared GPUs so start/restart order never fails. Also keep the default `--scheduler-checkpoint-extra-work-fraction 0.05` in production; setting `0` disables intermediate prefix checkpoints for only ~0.3% throughput gain on cold batches.

## Files

- `patches/flare-main-20261214.patch`, `patches/flare-v0.7.4.patch`: opt-in compatibility patches against `NVIDIA/hyperflare-inference`
- `build.sh`: clones, patches, and builds the `flare` release binary
- `download.sh`: downloads `PureTensorAI/DeepSeek-V4.1-Flash-1214-FLARE` (`gb202` TP4 deployment)
- `serve.sh`: serves in `prod` or `bench` mode
- `oc.py`: volatile NVML clock-offset and fan helper
- `publisher.json`: PureTensorAI public Ed25519 verification profile (`8df015fa69db57a53f193dcdd230af31580979b412b4960ebe7c07e11ac76a59`)
- `host/nvidia-p2p.conf`, `host/nvidia-ro.conf`: required PCIe P2P and relaxed-ordering modprobe configs
- `results.json`: machine-readable summary of all verified runs
