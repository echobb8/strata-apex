<p align="center">
  <img src="docs/assets/strata-apex-banner.png" alt="STRATA-APEX" width="720">
</p>

<p align="center">
  <strong>Native Apple Silicon Metal 4 LLM &amp; Local Agent Swarm Inference Engine</strong>
</p>

Strata Apex is a from-scratch C++20 / Objective-C++ / Metal 4 inference engine built specifically for Apple Silicon unified-memory Macs. It compiles with only Apple Xcode Command Line Tools, links **zero third-party C++ libraries**, and embeds all Metal shaders directly inside a single self-contained `strata-apex` binary.

---

## Highlights

- **Zero-Copy 16 KiB Page-Aligned `.strata` UMA Bundles:** Direct `mmap` → `newBufferWithBytesNoCopy` weight mapping (`0` steady-state major page faults, `0` swap).
- **Persistent `MTLBinaryArchive` Shader Cache:** `0` spill-risk PSOs (`0/505` on Inkling-2-Mini) and `~15–21 ms` warm startup across all engines.
- **Inkling-2-Mini (26B Looped MoE, ~14.2 GiB fast bundle + ~0.57 GiB DFlash2 drafter):**
  - **DFlash2 + VCAP + Exact BV Speculative Decoding:** Native 5-layer `Q8_0` diffusion drafter with adaptive verification (`VCAP`), exact batched verification (`Exact BV`), hardware CPU-coherent `MTLSharedEvent` spin-fencing, 2-Stage Bitplane exact `Q8_0` LM head (`--bitplane-head`), plus fallback DSpark Block-8 MTP (`K=0..7`) and `W=4` Beam Tree (`--tree-spec`).
  - **Metal 4.1 NAX Prefill & FA2 v2:** Double-buffered Morton-swizzled FP16/INT8 NAX, native `32×32` INT8 MoE, 2-TG/core (`16 KiB`) FA2 v2, zero-scratch Direct `Q8_0` KV FA2, and opt-in `NAInt8Attention` (`--int8-prefill`, with `STRATA_INT8_GUARD_PASS01=1` for `<0.003` KL).
  - **Iteration-Level Continuous Batching & Batched Cold Prefill (`--max-batch 1..64`):** Ragged batched cold prefill (`B=1..16`), Sarathi-Serve chunked long-prompt interleaving, and 1-CB `B=1..16` batched DFlash2 Swarm speculation with **100% bit-exact cross-stream isolation (`Batch=Solo`)** across both FP16 and INT8 prefill (`F16` and `Q8` KV).
  - **Native 1M Context (`1,048,576` tokens):** Full FP16 KV and vectorized `vec16` per-head `Q8_0` KV (`--kv-cache q8`), plus multi-slot LRU prefix caching.
  - **Lossless Native Metal Vision Encoder:** Zero-dependency `ImageIO` / `CoreGraphics` + 23-layer ViT (`inkling2_vision.strata`, `~610 MiB`) supporting OpenAI `image_url` payloads.
  - **Single-Server Hot-Swap (`--no-refusal`):** Serves stock and `--no-refusal` variants simultaneously (`+76 MiB` `wo` overlay) with strict KV and prefix-cache isolation.
- **Additional Built-In Frontier MoE Engines:** **Qwen3.8-Flash-Next (180B MoE + NVMe PLE)** and **GLM-5.3-Flash (320B MoE)** with speculative MTP, paged KV, and zero-pause compaction.
- **Built-In `STRATA // APEX` Benchmark (`strata-apex-bench`):** Terminal benchmark cards covering context scaling, NIAH recall, prose/code decode speedups, and live concurrent swarm throughput.

---

## Requirements

- **Apple Silicon Mac** (M5 / M4 recommended for Metal 4 NAX & SME2; Metal 3.1 fallback supported on earlier Apple Silicon)
- **macOS 14 (Sonoma) or newer** (minimum for Metal 3.1 fallback on Inkling-2-Mini, Qwen3.8-Flash-Next, and Qwen3.8-27B; **macOS 26 (Tahoe) or newer** recommended for Metal 4 NAX tensor ops and required for GLM-5.3-Flash; **Xcode Command Line Tools** via `xcode-select --install` for building from source)
- **Unified Memory Recommendations:**

| Mac UMA | Recommended Workloads |
| :--- | :--- |
| **24–32 GB** | Inkling-2-Mini solo (`16K–64K`, `--kv-cache q8`) or 2–4 agent swarms |
| **48–64 GB** | Inkling-2-Mini up to `256K` solo or 4–8 agent swarms (`16K` ctx) |
| **128 GB+** | Inkling-2-Mini up to **1M context** (`--max-seq-len 1048576 --kv-cache q8`) or **16–32 agent swarms**, plus **Qwen3.8-Flash-Next (180B)** & **GLM-5.3-Flash (320B)** |

---

## Install

### Option 1 — Homebrew (Recommended)
```zsh
brew install echobb8/tap/strata-apex
```
*(Formula maintained in [echobb8/homebrew-tap](https://github.com/echobb8/homebrew-tap) and mirrored in [packaging/homebrew/strata-apex.rb](packaging/homebrew/strata-apex.rb).)*

### Option 2 — Prebuilt macOS Apple Silicon Release
Download `strata-apex-0.1.0-macos-arm64.tar.gz` (and its `.sha256`) from [GitHub Releases](https://github.com/echobb8/strata-apex/releases/latest):
```zsh
tar -xzf strata-apex-0.1.0-macos-arm64.tar.gz
cd strata-apex-0.1.0
./strata-apex doctor
```

### Option 3 — Build & Install from Source (Zero External Dependencies)
```zsh
git clone https://github.com/echobb8/strata-apex.git
cd strata-apex
make -j8 cli
make install PREFIX=/opt/homebrew   # installs `strata-apex` and `strata-apex-bench`
```

Verify your Mac's Metal GPU, UMA working-set budget, and recommended presets:
```zsh
strata-apex doctor
```

---

## Quickstart

### 1. Pull & Pack a Model
Requires `hf` / `huggingface-cli` (`brew install huggingface-cli` or `pipx install huggingface_hub`):
```zsh
# Downloads Inkling-2-Mini, converts & repacks to ~14.2 GiB fast bundle + Vision sidecar
strata-apex pull inkling-2-mini

# Optional: download a pre-packed .strata bundle directly from a HuggingFace repo
strata-apex pull inkling-2-mini --bundle-repo <hf-org>/<bundle-repo>
```
Bundles are stored in `~/.cache/strata-apex` (override via `STRATA_APEX_CACHE_DIR`; existing `~/.cache/strata` bundles are auto-detected).

### 2. Serve Solo, 1M Context, or a Local Agent Swarm (OpenAI-Compatible API)
```zsh
# Solo coding server (full MTP7 + Beam Tree + Bitplane speed, 64K context)
strata-apex serve inkling-2-mini

# 8-agent or 16-agent coding swarm (iteration-level continuous batching)
strata-apex serve inkling-2-mini --max-batch 8 --max-seq-len 16384
strata-apex serve inkling-2-mini --max-batch 16 --max-seq-len 16384

# Native 1M context window (per-head Q8_0 KV, ~37 GiB UMA solo)
strata-apex serve inkling-2-mini --max-seq-len 1048576 --kv-cache q8

# Check live health, memory, and active batch size
curl http://127.0.0.1:8080/health
```

### 3. Connect OpenCode (With ~400K Auto-Compaction)
```zsh
# Preview or write ~/.config/opencode/opencode.json
strata-apex setup-opencode --dry-run
strata-apex setup-opencode --context 432768 --output 32768
```
See [docs/opencode.example.json](docs/opencode.example.json) for a full standalone example config.

### 4. Interactive Terminal Chat & Benchmarks
```zsh
# Interactive Inkling-2-Mini REPL
strata-apex chat-inkling2

# Full STRATA // APEX benchmark card (512..32K + Prose/Code + 1..16x Swarm, median of 3)
strata-apex-bench inkling --int8-prefill --runs 3 --cooldown 60 --clear

# Extended 512..128K benchmark card with Q8 KV (reproduces the card below)
strata-apex-bench inkling --int8-prefill --kv-cache q8 --long --runs 3 --cooldown 60 --clear

# Fast Swarm & Concurrent Sessions card only (~15s)
strata-apex-bench inkling --swarm-only --clear
```

---

## Example Benchmark

Generated directly with `strata-apex-bench inkling --int8-prefill --kv-cache q8 --long --runs 3 --cooldown 60` on a **MacBook Pro · Apple M5 Max (18c CPU · 40c GPU · 128 GiB UMA · macOS 27.2.1)** running **Inkling-2-Mini (26B / 4.9B active · 15.2+0.6 GB · DFlash2+VCAP+BV · Q8 KV · INT8 Prefill · median of 3 · 60s cooldown · 0 swap)**:

<p align="center">
  <img src="docs/assets/strata-apex-benchmark.jpg" alt="STRATA-APEX Example Benchmark Card on Apple M5 Max" width="760">
</p>

| Benchmark | Workload / Config | Standard | Turbo / Steady Agg | Scaling / Notes | Memory | Verification |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **Prefill Peak** | `4,096` ctx (`INT8` NAX · `Q8` KV) | `122.5 t/s` | **4,689 t/s** | `44.6` mod. TOPS (`37%` of `120T` sustained, `874 ms` TTFT, `154.4/s` Turbo) | `21.6 GB` | `PASS` (`7/7` NIAH `512..128K`) |
| **Long-Context Prefill** | `32,768` ctx (`INT8` NAX · `Q8` KV) | `107.1 t/s` | **4,357 t/s** | `47.9` mod. TOPS (`7.52 s` TTFT, `121.2/s` Turbo decode) | `22.0 GB` | `PASS` |
| **Long-Context Prefill** | `65,536` ctx (`INT8` NAX · `Q8` KV) | `94.1 t/s` | **3,925 t/s** | `49.5` mod. TOPS (`16.70 s` TTFT, `104.0/s` Turbo decode) | `22.6 GB` | `PASS` |
| **Long-Context Prefill** | `131,072` ctx (`INT8` NAX · `Q8` KV) | `75.3 t/s` | **3,275 t/s** | `51.8` mod. TOPS (`43.2%` of `120T`, `40.02 s` TTFT, `75.1/s` Turbo) | `23.7 GB` | `PASS` (verified to `1M-1`) |
| **Code Decode (Greedy)** | `256` tok · Direct DFlash2 | `127.0 t/s` | **226.7 t/s** | `1.79x` (`4.32 tok/step`, `2.24` mod. TOPS, `30%` mod. BW) | `21.6 GB` | `Turbo=Standard` |
| **Code Decode (T=0.6)** | `256` tok · Direct DFlash2 | `120.2 t/s` | **221.6 t/s** | `1.84x` (`4.05 tok/step`, `2.19` mod. TOPS) | `21.6 GB` | `Not verified` |
| **Swarm · 1 Solo (DF2)** | `128` tok · `16K` ctx · `Q8` KV | `127.0 t/s` | **182.2 t/s** | `1.44x` steady decode (`119.0/s` E2E wall) | `36.2 GB` | `Solo DF2` |
| **Swarm · 4 Agents (DF2)** | `128` tok/ag · `16K` ctx · `Q8` KV | — | **277.3 t/s** | `69.3/ag` steady (`264.8/s` E2E wall, `2.18x` vs Std) | `36.2 GB` | `Batch=Solo` (`4/4`) |
| **Swarm · 8 Agents (DF2)** | `128` tok/ag · `16K` ctx · `Q8` KV | — | **435.5 t/s** | `54.4/ag` steady (`394.9/s` E2E wall, `3.43x` vs Std) | `36.2 GB` | `8/8 Clean` |
| **Swarm · 16 Agents (DF2)** | `128` tok/ag · `16K` ctx · `Q8` KV | — | **642.4 t/s** | `40.1/ag` steady (`528.1/s` E2E wall, `5.06x` vs Std, `0` swap) | `36.3 GB` | `16/16 Clean` |

> **Notes:** `GB` values are decimal gigabytes (`10^9` bytes). `Mod. TOPS` and `% mod. BW` are analytical models against sustained M5 Max ceilings (`120.0 TOPS` INT8 / `60.0 TOPS` FP16, `614 GB/s` UMA; max Standard decode `369.7 GB/s = 60.2%` accounting for Bitplane-Head), not hardware counter measurements. Default prefill is exact FP16 (`0.000000` KL); opt-in `--int8-prefill` is approximate (`Turbo=Standard` and `Batch=Solo` verify bit-exact speculative and cross-stream equivalence under the same prefill mode; set `STRATA_INT8_GUARD_PASS01=1` for `<0.003` KL). With `--cooldown 60`, 3-run spread stayed within `4.2%` max prefill (`65,536` ctx) and `6.9%` max decode (`Prose 0.6`). Swarm `Steady Agg` measures full-overlap decode across all active streams (`c<=16` batched DFlash2); `E2E wall` includes request admission and ragged batched cold prefill.

---

## Development & Test Suites

```zsh
make -j8 all test_model test_dflash2 test_gpu test_hw test_cli
./build/test_model   # 6/6: packer, unbiased FR-Spec Monte Carlo, E8S-18, Q8_0 KV
./build/test_dflash2 # 1413/1413: DFlash2 converter, Exact BV, VCAP scheduler
./build/test_gpu     # 30/30: NAX GEMM, Bitplane, Beam Tree, DFlash2, MTLSharedEvent, FA2 v2 / Direct Q8 / NAInt8, Continuous Batching, 1M Split-KV, 4-mode Swarm Parity
./build/test_hw      # 4/4: SME2 FMOPA, F_NOCACHE QD64 NVMe, 16c ANE probe
./build/test_cli     # End-to-end CLI, Chat REPL, OpenAI Server, Continuous Batching & Chunked Interleaving
```

To build a standalone macOS arm64 release archive locally:
```zsh
make dist
```

For deep Apple Silicon architecture notes, see [docs/STRATA_M5_ARCHITECTURE_REPORT.md](docs/STRATA_M5_ARCHITECTURE_REPORT.md).

---

## License

Released under the [MIT License](LICENSE).
