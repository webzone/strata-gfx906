# Strata for AMD Instinct MI50 / MI60

**Source version: upstream main `209be8e61` (`v0.2.28-65-g209be8e61`)** (merged into `gfx906` on
2026-12-06; engine version `0.1.75.2`, upstream's `MIN_ENGINE` `(0, 1, 46)`, Terminal and app 0.2.28,
Control `0.1.75.2`). The merge and installation records are in [docs/GFX906.md](docs/GFX906.md).

**Running on T5810:** from 2026-12-11 the T5810 serves **Qwen4-35B-A3B-Abliterated-ShortThink-CodeAgent (`GSQ-RCO-IQ3_XXS`)** as two independent
single-MI50 HTTP services — GPU 0 on `0.0.0.0:8081` (`run-qwen4-gsq-g0-8081.json`, pinned to physical cores `0-2,6-8`)
and GPU 1 on `0.0.0.0:8082` (`run-qwen4-gsq-g1-8082.json`, pinned to physical cores `3-5,9-11`) — running the fork's
Phase C.1 `q4_lite` build `build-q4lite-rocm10/strata` `0.1.75.2` + `gfx906-kit v0.4.1` (ROCm 7.10, SHA-256
`f860a260…`, backup `strata.20261208-b18caa9e.bak`, all `10,240/10,240` experts 100% resident in each card's 32 GiB
HBM2 with `5,523 MiB` free after `T=1..8` HIP graph capture, `--max-context 327680 --kv fp16 --prefill 16384
--no-prefill-borrow`, `16:2` Qwen4 DFlash2 `spec=8` / `conf=0.55`, and the `C1_qkvz_gdn` switches
`STRATA_V4_REPACK_GFX906=1`, `STRATA_GR_Q8_GFX906=10`, `STRATA_GEMM_Q8V_GFX906=1`, `STRATA_I8_IQ_DOWN_GFX906=1`,
`STRATA_QKVZ_MERGE_GFX906=1`, `STRATA_GDN_PREFETCH_GFX906=1`), sharing **one physical 40.96 GB RAM copy** of the
BF16 PLE/n-gram table at `/dev/shm/qwen4-35b-a3b-ngram-bf16.gguf` (`Pss = 20,000,450 kB` per process, `Private = 0 kB`)
plus `24 GiB` / `32` slots Conversation Cache RAM per card (`52 GiB` host RAM available).
See [docs/GFX906.md](docs/GFX906.md).

**Key features in this release:**
- **Concurrent execution:** Multi-slot concurrent request batching and decoding across independent context sequences.
- **GPU vision:** Experimental gfx906 HIP GPU-accelerated image encoding (`--vision gpu`) alongside upstream CPU fallback.
- **Measured on T5810 dual MI50 (v0.1.75.2 `q4_lite`, ROCm 7.10, `Qwen4-35B-A3B-UD-Q4_K_XL`, 2026-12-07,
  independent GPU 0 `:8081` + GPU 1 `:8082`, disjoint physical CPU cores, shared 11.52 GB RAM n-gram table, 64 GiB
  Conversation Cache RAM, 262K int8 KV / 128K resident + Qwen4 `16:2` DFlash2 `spec=8` `conf=0.55` + MI50 `f16c`
  rocBLAS table + K-quant tile-8 `i8b_kernel`):**
  solo greedy decode reaches **137.60 tok/s** (`:8081`) / **138.50 tok/s** (`:8082`) on C++17 code and **111.20–111.40
  tok/s** on prose (byte-identical outputs across cards); simultaneous dual-MI50 decode aggregates **256.40 tok/s** sum
  (**200.13 tok/s** wall) on mixed coding prompts and **225.10 tok/s** sum (**188.43 tok/s** wall) on matched SPSC
  prompts. Cold 1-chunk ~8K prefill (`cached_tokens: 0`) reaches **1,528.3 tok/s real** solo (`:8081`, 7,919 new tok)
  and **3,042.8 tok/s sum** (**2,957.2 tok/s** wall; `1,527.0` + `1,515.8`) simultaneously across both MI50s; sustained
  11K–22.5K cold prefill holds **1,491.7–1,492.5 tok/s real**. A warm Turn 2 restored from Conversation Cache RAM
  (`10,939` tokens restored in `28.9 ms`, `10,967` total = `10,939` reused + `28` new in `250.0 ms`) runs at
  **43,868.0 tok/s effective** (acceptance speed only, not compute throughput) and **112.0 tok/s real**. See
  [MI50 workload results](#mi50-workload-results).
- **Archived dual-MI50 Qwen3.8-Flash-Next (v0.1.42, ROCm 10, IQ3_S, 2026-10-10/11):** single-request live traffic
  44.9–67.1 tok/s decode, 601.6 tok/s cold real prefill; 4-concurrent `--batch-groups 2` 87.9 tok/s aggregate decode,
  405.4–412.5 tok/s real prefill. Archived in [docs/GFX906.md](docs/GFX906.md).

**`strata-gfx906` is an AMD-focused Strata fork for gfx906 accelerators.** Current T5810 builds use the upstream `STRATA_HIP_GFX906` text engine and the fork HIP GPU vision encoder, both with ROCm 10. The fork wave64 text backend is deprecated for deployment. Both current components target the real `gfx906` architecture. See [current build selection](docs/GFX906.md#deployment-decision-which-gfx906-path-is-current-2026-10-06).

This fork is specifically tuned to run **Qwen3.8-Flash-Next** using model weights in **GGUF** format. The model's native/trained context length is **262,144 tokens**. The `--context` setting configures runtime capacity; hardware limits may justify choosing less. Native context is not an extended-RoPE setting, and it does not imply that full-length inference has completed acceptance testing on every system.

The gfx906 backend is experimental and must be enabled explicitly. The validation documented in this repository has been performed on MI50 hardware. MI60 is an intended same-architecture target, but has not been independently validated here.

## MI50 workload results

This section keeps the **newest** workload observation. Older observations (including the v0.1.42 ROCm 10
Qwen3.8-Flash-Next IQ3_S live single-request and four-concurrent measurements) are archived under their own dated
headings in [`docs/GFX906.md`](docs/GFX906.md). Each entry names its decode rate and both prefill rates (**real**
new tokens/s with `cached_tokens: 0` vs **effective** whole prompt/prompt phase).

### Current observation — v0.1.75.2 (`q4_lite`) + `gfx906-kit v0.4.1` on ROCm 7.10: single-MI50 7-arm isolated A/B (`C1_qkvz_gdn`, 2026-12-11, `Qwen4-35B-A3B-Abliterated-ShortThink-CodeAgent-GSQ-RCO-IQ3_XXS`)

Paired 7-arm isolated live HTTP A/B measurement on T5810 GPU 1 (`HIP_VISIBLE_DEVICES=1`, `taskset -c 3-5,9-11`, ROCm 7.10
`/opt/rocm-10.0/core-10.0`, GPU 0 `:8081` untouched), comparing the baseline settings (`A0_baseline`, `STRATA_GR_Q8_GFX906=9`,
40/40 layers on FP16 prompt path) against the recommended Phase C.1 champion **`C1_qkvz_gdn`**
(`STRATA_V4_REPACK_GFX906=1`, `STRATA_GR_Q8_GFX906=10`, `STRATA_GEMM_Q8V_GFX906=1`, `STRATA_I8_IQ_DOWN_GFX906=1`,
`STRATA_QKVZ_MERGE_GFX906=1`, `STRATA_GDN_PREFETCH_GFX906=1`) on `Qwen4-35B-A3B-Abliterated-ShortThink-CodeAgent-GSQ-RCO-IQ3_XXS`
(`--max-context 327680 --kv fp16 --prefill 16384 --no-prefill-borrow --expert-cache 10240 --ple-io ram`, shared
`/dev/shm/qwen4-35b-a3b-ngram-bf16.gguf`, DFlash2 `spec=8` `conf=0.55`). All 7 arms use **identical prompt token counts**
(`80`, `54`, `1,053`, `11,709`, `24,518`, `24,564`), keep all `10,240/10,240` experts 100% VRAM resident, capture all
`T=1..8` zero-doorbell HIP graphs (`27,118.0 -> 27,358.1 MiB`, `+240.1 MiB` net VRAM), and pass 4/4 exact needle checks.
All four `C1_*` arms produce **bit-identical** outputs (`sha=2b28bc69eb09` SPSC, `dc7335da1cbf` prose). Greedy
(`temperature: 0`, `reasoning_effort: "none"`), server-reported `timings` and `usage`. Full 7-arm isolated ablation
(including `C1_base`, `C1_qkvz`, `C1_gdn`, `C2a_v4_moe_c1`, and `C2b_all_c1`), `201/201` zero-spill ELF audit,
`61/61` parity proofs, and raw JSON:
[docs/gfx906-results/20261211-phase-c1-tuned/README.md](docs/gfx906-results/20261211-phase-c1-tuned/README.md).

| Rate | Value (`C1_qkvz_gdn` vs `A0_baseline`) | How it was measured |
| --- | ---: | --- |
| **Decode — solo single MI50, C++17 SPSC (256 tok, DFlash2 `spec=8`)** | **143.00 tok/s** (vs `131.67 tok/s`, **+8.6%**) | `predicted_per_second` (`cached_tokens: 0`), 80-tok TTFT `336.5 ms` vs `1,003.0 ms` (**2.98×**), acceptance `165/223` vs `168/215` |
| **Decode — solo single MI50, prose (256 tok, DFlash2 `spec=8`)** | **112.88 tok/s** (vs `103.14 tok/s`, **+9.4%**) | `predicted_per_second` (`cached_tokens: 0`), acceptance `125/168` vs `124/167` (`C2b_all_c1` reached `113.07 tok/s`) |
| **Prefill — real (cold ~1K, `cached_tokens: 0`)** | **1,140.23 tok/s** (vs `497.31 tok/s`, **+129.3% / 2.29×**) | `(prompt_tokens − cached_tokens) / prompt_ms` (`1,053` new tok in `923.5 ms` vs `2,117.4 ms`); exact needle (`MI50-C1-PP1K-OK`) |
| **Prefill — real (cold ~12K, `cached_tokens: 0`)** | **1,504.78 tok/s** (vs `1,270.76 tok/s`, **+18.4%**) | `(prompt_tokens − cached_tokens) / prompt_ms` (`11,709` new tok in `7,781.2 ms` vs `9,214.2 ms`; `C1_base` `1,506.14`); exact needle (`MI50-C1-NEEDLE-12K-OK`) |
| **Prefill — real (cold ~24K sustained, `cached_tokens: 0`)** | **1,480.77 tok/s** (vs `1,282.15 tok/s`, **+15.5%**) | `(prompt_tokens − cached_tokens) / prompt_ms` (`24,518` new tok in `16,557.6 ms` vs `19,122.6 ms`); exact needle (`MI50-C1-NEEDLE-24K-OK`) |
| **Prefill — effective (warm ~24K Turn 2, acceptance speed only)** | **174,089.3 tok/s** (vs `149,598.1 tok/s`, **+16.4%**) | `prompt_tokens / prompt_ms` (`24,564` total = `24,533` cached + `31` new in `141.1 ms`); **real** rate on those `31` new tokens is **219.70 tok/s** (vs `188.79`, **+16.4%**); warm decode **174.22 tok/s** (vs `147.82`, **+17.9%**); acceptance speed only, not compute throughput |

Conditions and limits for this entry: single-round 7-arm live HTTP A/B on GPU 1 only (`temperature: 0`,
`reasoning_effort: "none"`), followed by owner-approved rolling deployment to live `:8081` (GPU 0) and `:8082`
(GPU 1) verified byte-identical (`sha=2b28bc69eb09`, `:8081` `142.61` SPSC / `1,508.1` cold 10.4K real, `:8082`
`143.08` SPSC / `1,494.9` cold 10.4K real). Experimental `STRATA_V4_REPACK_GFX906=2` arms (`C2a_v4_moe_c1`
and `C2b_all_c1`) lifted prose decode to `112.06–113.07 tok/s` and 12K real prefill to `1,468.5–1,471.8 tok/s` but
still trailed `C1_qkvz_gdn` on SPSC decode (`135.16–135.64 tok/s`) on this 2-byte-unaligned IQ model and remain
opt-in. Not measured in this pass: dual-GPU simultaneous traffic, multi-round variance, sampled decoding, thinking
chains, `--batch > 1`, vision, `UD-Q4_K_XL` K-quant experts with `V4_REPACK=2`, or MI60 hardware. Earlier observations
(2026-12-11 Phase C `v0.4.0`, 2026-12-10 `v0.3.0`, 2026-12-07 dual-MI50 `UD-Q4_K_XL`, and v0.1.42 ROCm 10) are archived
verbatim in [`docs/GFX906.md`](docs/GFX906.md).

## What this fork supports

- AMD Instinct **MI50 / MI60 (`gfx906`)** with Linux, ROCm, HIP, and hipBLAS. MI50 is the hardware validated so far; consult the guide before assuming MI60 compatibility in a particular system.
- **Qwen3.8-Flash-Next GGUF** weights. The engineering/validation (acceptance) configuration uses **GSQ-RCO IQ2_XS**; a **GSQ-RCO IQ3_S** pack is also prepared on the reference server and selected manually at launch (live observations above). Neither is the only supported quantization: the setup supports Qwen GGUF variants including Q2_0, IQ2_XS, IQ3_XXS, and IQ3_S; the Coder family also offers IQ1_M. Choose among available variants according to the desired quality, RAM/VRAM, disk capacity, and speed. The GGUF filename describes the pack variant, not every tensor's internal quant type.
- Single-GPU inference and experimental multi-GPU **contiguous-layer / pipeline splitting**. This is not tensor parallelism.
- CPU/GPU hybrid expert execution and speculative decoding with the supported MTP setup.

This is not a general claim that every feature or model in upstream Strata is available on gfx906. The HTTP server serializes requests by default; configured batch slots can decode concurrently. This fork adds an experimental Linux gfx906 HIP image encoder (`--experimental-gfx906 --vision gpu`) alongside upstream's CPU encoder. It expands BF16 vision weights losslessly to FP32 in memory; see [the measured scope and activation-arithmetic limits](docs/GFX906.md#experimental-hip-vision-on-v0139) before enabling it. The [current T5810 deployment](docs/GFX906.md#single-request-live-traffic-on-the-deployed-v0142-engine-read-only-metrics-2026-10-11-010109010634-utc) is the upstream gfx906 text engine built from the **v0.1.42 / `61b3fb5d`** merge (`7f104978`) with this fork's conversation-copy fix on top, for **ROCm 10** (`build-text-rocm10/strata`, `ff24e50b…`, installed 2026-10-11 04:02 UTC; the `0550f3f2…` v0.1.42 build is kept beside it as `strata.v0142-0550f3f2.bak`, and the previous validated **v0.1.40.1 / `82f46a8`** artifact `bc1102ba…` with engine fix `74583c6` as `strata-v0.1.40.1`) plus this fork's HIP GPU vision encoder (`709fc4d2…`, unchanged). Accepted scopes ([independent audit receipt](docs/gfx906-results/20261007-rocm10-context-cache/README.md), validated on the `bc1102ba…` artifact): four-slot pipeline/2-group ~32K-token parity with slot-cache reuse, 65K-token solo parking/reuse, 36K-token HTTP bursts, and Web CORS support. The 8082 service runs the v0.1.42 pair; the owner starts it manually. A read-only `GET /metrics` at 2026-10-11 01:06:34 UTC reports engine `0.1.42` with the production IQ3_S settings (4 batch slots, `--batch-groups 2`, `--kv int8 --kv-resident 32768`, `--spec 4`, `pcie_frac 0.00`).

## Install and build

### Requirements

- Linux with the AMD GPU driver/KFD and an existing **ROCm 10 HIP + hipBLAS** installation. The current deployment/build target is **ROCm 10**, on T5810 explicitly `/opt/rocm-10.0/core-10.0`; see [current build selection](docs/GFX906.md#deployment-decision-which-gfx906-path-is-current-2026-10-06). For the setup script, if ROCm is outside `/opt/rocm`, set `ROCM_PATH` to its installation directory. The example CMake preset itself points to `/opt/rocm`.
- An **AVX2-capable x86-64 CPU**; v0.1.31 explicitly rejects CPUs without AVX2. The tested Xeon E5-1650 v3 meets this requirement.
- Python 3.10 or newer with `venv`/`pip`, Git, and a C++ compiler. `setup.sh` creates `terminal/.venv` and installs the pinned Python dependencies there. It compiles the HIP engine locally for gfx906.
- Disk requirements depend on model and quantization. A clean **IQ2_XS** install needs roughly **80 GB or more** of free space across the model/data volume; keep at least 4 GiB free on the system volume. The installer checks required space before downloading. Use `--data-dir` to place model data on a larger disk.

### Archived experimental installer (build engine, prepare model, do not start yet)

```bash
git clone --branch gfx906 https://github.com/webzone/strata-gfx906.git
cd strata-gfx906

export STRATA_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"

./setup.sh \
  --backend hip \
  --experimental-gfx906 \
  --family qwen \
  --model IQ2_XS \
  --gpus 0,1 \
  --context 262144 \
  --kv int8 \
  --host 0.0.0.0 \
  --api-key "$STRATA_API_KEY" \
  --port 8095 \
  --yes \
  --no-start
```

This first run creates `terminal/.venv` and fetches the pinned llama.cpp source. It downloads two model shards (about 68 GB) and selected MTP tensors (about 5.2 GB). It builds the HIP engine, prepares the model, and writes a config and launcher under `terminal/`.
The example selects two GPUs. Use `--gpu 0` for one card. GPU numbers are the AMD indices printed by the installer. Two MI50s can use automatic layer placement or an explicit `--layer-split 24`.

The install example configures the model's native **262,144-token** context. A lower value can reduce memory use on a constrained system, but it is a runtime cap below the model's native length. Omit `--no-start` if you want setup to launch the server immediately after installation.

For a lower-level developer rebuild after setup has fetched the pinned dependency, use:

```bash
(cd engine && cmake --preset hip-gfx906 && cmake --build --preset hip-gfx906)
```

This compiles the engine only; it does not download model files or create a serving config. See the [gfx906 development guide](docs/GFX906.md) for the dual-GPU test preset and the full regression coverage. Do not set `HSA_OVERRIDE_GFX_VERSION` or use a wheel built for a different GPU architecture.

Upstream's RDNA paths are retained: gfx1100, gfx1101, gfx1200 and gfx1201, including community-validated
RX 7800 XT / 7700 XT and RX 9060 XT support, plus community-reported gfx1030 (RX 6800 / 6900). See [AMD_HIP](docs/AMD_HIP.md) for their scope and
[Multi-GPU](docs/MULTI_GPU.md) for pipeline details. Those cards may use family-specific TheRock wheels;
**MI50 / MI60 may not** and always require `--experimental-gfx906` plus an existing system ROCm SDK.

**Next time**, run `./setup.sh` again with the same options: it starts right away and nothing large is
downloaded twice. `./update.sh` updates the source and rebuilds the engine and Python packages without
starting inference; on this fork it runs `git pull --ff-only` on the `gfx906` branch, so upstream merges
arrive as reviewed fork commits rather than through that pull. Model files are not touched. For gfx906,
always pass `--experimental-gfx906` again; see [docs/GFX906.md](docs/GFX906.md) rather than upstream's
RDNA wheel defaults.

## Start and stop

On T5810, use the existing `run-iq3-s.sh` / `run-iq2-xs.sh` launchers and the
[ROCm 10 build selection](docs/GFX906.md), rather than rebuilding the deprecated text backend
with the experimental installer/preset above. The install examples describe that archived path.

**Is it fast on your PC?** Run `BENCH.bat` (`./bench.sh`): about 5-10 minutes, it measures chat, 4K/16K prompts and an agent-style session with your own settings and writes a report to share ([how](docs/COMMUNITY_BENCHMARKS.md#run-the-benchmark)). On MI50 / MI60, the same report must name the fork build it measured; see [COMMUNITY_BENCHMARKS](docs/COMMUNITY_BENCHMARKS.md) and [docs/GFX906.md](docs/GFX906.md).

After the install command above, start the generated launcher (for the example, `IQ2_XS`):

```bash
./terminal/run-iq2_xs.sh
```

It starts the server in the foreground and opens the local web app when the model is ready. The example listens on all interfaces and requires the API key generated above. On the server itself, open **<http://localhost:8095/>**; from another device, use the MI50 host's IP address and provide the API key. The OpenAI-compatible API is at `http://<MI50-host>:8095/v1`.

To run without the generated launcher or browser-opening behavior, start the server directly:

```bash
terminal/.venv/bin/python terminal/serve/server.py \
  --engine strata \
  --config terminal/strata-iq2_xs.json \
  --host 0.0.0.0 \
  --port 8095
```

The generated config contains the API key, so the server enforces it when started directly. Stop it with **Ctrl+C** in the server terminal. The server shuts down the HTTP listener and engine gracefully; if needed, a second Ctrl+C forces the engine to exit. Restart by running the launcher again. Changes to the setup options below require stopping the server first.

Web API CORS defaults to accepting any origin on `/v1/*`. Set `"cors_origins": []` in the saved
config to disable it, or supply an explicit origin list to restrict it.

`0.0.0.0` exposes the listener on all network interfaces. Always configure a strong API key and firewall restrictions; never publish the generated config or API key. If you need only local access, use a loopback bind instead.

## Startup and tuning options

There are two groups of options. `setup.sh` options choose and save the model/server configuration. Engine options live in the generated config's `args` list.

### Setup options

| Option | Purpose |
| --- | --- |
| `--backend hip --experimental-gfx906` | Required for the experimental MI50/MI60 gfx906 path. Keep both on initial install or when creating a new gfx906 model config. |
| `--model Q2_0|IQ2_XS|IQ3_XXS|IQ3_S` | Choose a Qwen3.8-Flash-Next GGUF quantization. For the Coder family, use `--family coder --model IQ1_M`. The tested IQ2_XS option is not the only supported one. |
| `--gpu 0` / `--gpus 0,1` | Select one AMD GPU or an ordered multi-GPU layer split. `--gpus` saves the selection; GPU numbering follows the AMD indices reported by setup. |
| `--layer-split 24` | Optional layer boundary for a two-card run; omit it to let the engine place the split automatically. This is a layer/pipeline split, not tensor parallelism. |
| `--context 262144` | Set the runtime capacity up to the model's native 262,144 tokens. Lower it only if hardware memory requires it. |
| `--kv int8`, `--kv q4_0`, `--kv k8v4` | Choose the KV-cache format when supported by the selected context. The installer's default is context-dependent. |
| `--port 8095` | Set the HTTP port. |
| `--host 0.0.0.0` / `--api-key SECRET` | Listen on all interfaces; always use a strong API key and firewall rules. |
| `--parallel N` | Number of concurrent requests to decode simultaneously (batch slots, 1..8; default 1). Enables multi-slot batching in the generated config (`"parallel": N`). |
| `--vision gpu\|cpu\|none` | Image processing mode. On gfx906, `--vision gpu` builds and configures the experimental HIP vision encoder (`strata-vision`) with FP32 weight expansion; `cpu` runs the encoder on host CPU threads. |
| `--vision-tokens N` | Maximum image tokens per picture (e.g. `--vision-tokens 768`). |
| `--data-dir DIR` | Place the model data, packs, and MTP files on another disk. |
| `--models-dir DIR` / `--gguf-dir DIR` | Choose the GGUF download directory or reuse an existing folder containing the model shards. |
| `--no-start` | Finish installation and write the launcher without starting inference. |
| `--setup` | Reconfigure an existing installation. Repeat backend, GPU/model, host, port, and API key choices, e.g. `./setup.sh --setup --backend hip --experimental-gfx906 --family qwen --model IQ2_XS --gpus 0,1 --context 262144 --kv int8 --host 0.0.0.0 --api-key "$STRATA_API_KEY" --port 8095 --yes --no-start`. |

The first setup also compiles the HIP engine automatically; `--build` is not needed for this AMD path. The installer may be run again with `--setup` to change saved options; stop the running server first, repeat the GPU/model/host/port/API-key choices you want to preserve, then relaunch the generated script. The API key is stored in the local generated config; keep that file private. Set `STRATA_API_KEY` to the same saved key before using the reconfiguration example.

### Direct server options

When invoking `terminal/serve/server.py` directly, pass `--engine strata` and `--config <file>`.

| Option | Purpose |
| --- | --- |
| `--host 0.0.0.0` | Listen on all interfaces; use with `--api-key` and firewall restrictions. |
| `--port 8095` | Override the configured HTTP port for this start. |
| `--api-key SECRET` | Require a key on API routes; required if listening on `0.0.0.0`. |
| `--gpu 0` | Choose GPU(s) for this start; the AMD indices are those reported by the setup script. |
| `--open` | Open the local web interface after the model is ready. |
| `--slot-save-path DIR` | Directory for saving/restoring slot session state via `/slots/{id}?action=save|restore`. |

### Engine options

To change engine tuning, edit the generated `strata-iq2_xs.json` and preserve its existing required paths/flags. Change the corresponding values in the `args` array rather than adding duplicate flags. Common options include:

| Engine option in `args` | Purpose |
| --- | --- |
| `--max-context N` | Engine context capacity (normally set through installer option `--context`). |
| `--kv fp16|int8|q4_0|k8v4` | KV-cache representation. `k8v4` (int8 K + rotated Q4_0 V, 816 B/cell) now supports streaming with `--kv-resident`. |
| `--kv-grow` / `--no-kv-grow` | Elastic KV-cache sizing; allocates VRAM only for cells reached, freeing remainder for expert cache (also `STRATA_KV_GROW=1/0`). |
| `--expert-cache auto|N` | GPU-resident expert-cache sizing. |
| `--prefill auto|N` | Prompt-processing chunk size. |
| `--spec N`, `--mtp DIR`, `--spec-min-p P` | Speculative decoding/MTP settings. The generated config supplies the required MTP path and verifier settings. |
| `--batch N` / `--slots N` | Engine batch slot count for concurrent decoding (2..8). Each slot maintains independent KV cache, GDN recurrence, and PLE states across GPU stages. |
| `--batch-mtp` | Enables MTP speculative drafting inside concurrent batch slots (needs `--batch`, `--mtp`, and `--spec`; also `STRATA_BATCH_MTP=1`). |
| `--batch-groups G` | Number of pipeline groups across layer-split GPUs (e.g. `--batch-groups 2`). Allows GPUs to decode distinct slot groups concurrently. |
| `--pipeline-windows N` | Dual-GPU layer-split pipelined verify windows (`1` or `2`); overlaps verification and prompt reading across cards. |
| `--trim-stage-weights` | With explicit `--layer-split`, keeps each GPU from allocating non-resident dense layers, freeing VRAM for batch slots and expert cache. |
| `--vram-reserve-later-mib N` | Separate VRAM headroom reserved on subsequent GPUs in a layer split. |
| `--lookup-chain K` | Chained prompt-lookup speculative drafting after MTP proposals (up to K tokens; `--lookup-chain-min M` sets prefix threshold, default 3). |
| `--mtp-q4 all|proj|head` | 4-bit quantized copies of MTP draft projections and/or draft head to reduce draft memory bandwidth. |
| `--mtp-hnorm pooled|stream` | Draft layer hidden-input RMS normalization mode (pooled over all 4 streams or per-stream). |
| `--adapt-async 1` | Asynchronous adaptive expert tier swapping on a helper thread with resident RAM mode. |
| `--prompt-cache N`, `--suffix-draft N` | Conversation/prompt reuse and suffix-based draft options. Prompt caching does not make the server concurrent. |
| `--prompt-cache-tail` | Single GPU: extra prompt checkpoint near prompt end at an existing chunk boundary. |
| `--pool-workers N` | CPU expert-pool worker count; this does not set request concurrency. |
| `--host-core first|last` | Host thread CPU core pinning (`first` physical core by default, or `last`; also `STRATA_HOST_CORE`). |
| `--vision` | Enables image token embedding ingestion support in the engine. |
| `--vram-reserve-mib N` | Headroom reserved in GPU VRAM for the vision encoder process (e.g. `1024`). |
| `--resident-budget-gib N` | RAM-tier budget for GGUF-in-place experts; remaining experts use the SSD/file tier. Experimental on gfx906 until revalidated. |
| `--prefill-pipe N` | **New in v0.1.45.** Opt-in. Size a layer split's prompt chunks for its pipeline: `1` = today's chunk count evened out, a number > 1 = the rig's b/a in tokens, `0` = off. Default off; `STRATA_PREFILL_PIPE` is the fallback. Not measured on MI50. |
| `--prompt-cache-spread` | **New in v0.1.45.** Opt-in. Keep prompt-cache checkpoints spread back from the end instead of keeping only the latest ones. Not measured on MI50. |
| `--conversation-cache-park-gain N` | **New in v0.1.45.** `--serve`: park a conversation only after it advanced N tokens past the snapshot it would replace, so a turn that grew by a few hundred tokens does not rewrite a whole snapshot. Default `0` = park every turn. The T5810 config sets neither this nor `--conversation-cache-min-tokens` beyond its existing value. |

With a multi-GPU config (`"gpu": [0, 1]`), the server wrapper supplies `--layer-split` from the config automatically; do **not** add a second `--layer-split` to `args`. The HTTP server serializes requests by default, but decodes concurrently up to the configured batch slots (`"parallel": N` in config / `--batch N` in engine args). API request fields such as `max_tokens` control the response length; they are not installer startup flags. This engine does not take llama.cpp-style `-c`, `-ngl`, or `--tensor-split` options.

For the engine's complete option list, run `./terminal/engine/strata --help` after installation. The archived **v0.1.30** MI50 regression run had **40 passed, 1 skipped and 0 failed** out of 41 tests, plus **18/18** Python entrypoint/download-safety tests. Skips and excluded tests are described in the [evidence notes](docs/gfx906-results/20261001/README.md); these software checks do not establish production readiness or long-run stability.

### New startup parameters in v0.1.45

Upstream v0.1.45 added no new `setup.sh` or `serve/server.py` command-line option. It added three engine
options (above), one server config key, and environment switches. The tables below list the ones that
touch a gfx906 run. Every switch is opt-in unless the row says it is a default. None of them has an MI50
or MI60 measurement in this fork; the numbers upstream quotes come from other cards. Put a switch in the
run config's `"env"` block (the T5810 `run-iq3-s.json` already carries `GPU_MAX_HW_QUEUES`,
`HSA_ENABLE_SDMA`, `HSA_FORCE_FINE_GRAIN_PCIE`, `STRATA_VERIFY_ALL_RESIDENT` and the ROCm 10 paths there);
the server exports it to the engine at start.

**Server config key (in the model JSON, not `args`):**

| Key | Purpose |
| --- | --- |
| `"answer_room": false` | From `max_tokens` 1024 up, a thinking request with **no** budget now gets one: `max_tokens` minus `min(max(512, max_tokens/4), max_tokens/2)`, so the answer keeps about a quarter of the cap instead of being cut off inside the thinking. Set this key to `false` for the old behaviour. The T5810 `run-iq3-s.json` sets `reasoning_budget_tokens: 4096`, so this rule does not fire there; it fires only for a request that sends `"reasoning_budget_tokens": 0`. |

**Behaviour that changed with no switch (applies on restart):**

- A request that sends no sampling now gets the model card's defaults for its family and thinking state.
  The order is: model card, then the config's `"sampling"` block, then the shared `POST /settings` values,
  then the request's own fields (#2685). The T5810 config pins `"sampling": {"temperature": 0}`, so the
  live service stays greedy; a config with no `"sampling"` block would stop being greedy by default.
- `max_tokens` counts thinking, with the answer-room rule above (#2207-family change).
- An engine option written as one entry of the config's `args` is split, and a JSON slip is reported with
  its place (#2267).
- Layer-split `auto` re-prices an unequal two-card rig before it applies the three-layer rule (#2644);
  the log line names the rule that chose the split. `STRATA_SPLIT_UNIFORM=1` restores the old uniform
  link-miss cost, and `STRATA_SPLIT_SPEED_SCALE=<float>` scales each stage's speed (a test seam).

**Environment switches that reach a gfx906 run:**

| Switch | Purpose and gfx906 status |
| --- | --- |
| `STRATA_FILE_CACHE_OLD_RULE=1/0` | The file tier's old room rule. **On gfx906 the old rule is the default** (#1752: ROCm suspends queues while a kernel reclaims around the HMM-tracked arena). The switch forces either way on any Linux build. |
| `STRATA_PRIMARY_DEVICE=N` | Pick another visible ordinal as the primary device. Upstream documents it for Windows; unset or `0` is the default. |
| `STRATA_SPLIT_OVERLAP=1` | Overlap a layer split's hand-off with a GPU-raised ready word (different cards only). Upstream measured it on 2x RX 7900 XTX. The T5810 config leaves it off; the fork's mapped-host hand-off stays the synchronized one. Untested on MI50. |
| `STRATA_SPLIT_WAIT_MS=N` | Bound the reading stage's GPU wait for that flag (default 30000, `0` = no bound). Only meaningful with `STRATA_SPLIT_OVERLAP=1`. |
| `STRATA_HANDOFF_PIPE=P` | A layer split hands a prompt chunk to the next card in P pieces (2..16), gated by events, on a persistent thread. Untested on MI50. |
| `STRATA_SLOT_COPY_DIRECT=1`, `STRATA_SLOT_COPY_BATCHSYNC=1`, `STRATA_SLOT_CKPT_MOVE=1` | Faster admission: device-to-device running-state copy, one device sync for the queued copies, and a moved turn checkpoint. On gfx906 a copy whose endpoint is plain host memory still stages through this fork's pinned bounce scratch and waits for its slice, so `BATCHSYNC` only batches the device-accessible legs. Untested on MI50. |
| `STRATA_CKPT_POOL=1`, `STRATA_CKPT_THREADS=1` | Save a checkpoint into a dropped one's vectors; save a split's stage parts at once. Untested on MI50. |
| `STRATA_ADMIT_MERGE_FIRST=1` | An admission reads its last prompt tokens and its first token in one window (all-experts-resident only). Untested on MI50. |
| `STRATA_PIPED_CONCURRENT=1` (+ `_PRIO`, `_UNPIN`, `STRATA_PIPED_READ_PIECE`, `STRATA_PIPED_DECODE_MIN_MS/_MAX_MS`) | Read a prompt on its own thread while the slot groups keep decoding. Upstream measured it on other rigs. Untested on MI50. |
| `STRATA_BATCH_ATTN_ROWS=1`, `STRATA_BATCH_GDN_GROUPS=1` | One launch per window for block scores, top-k, decode attention, and the GDN recurrence. Not with KV streaming. Untested on MI50. |
| `STRATA_KV_HOST_REGISTER=1/0` | Force the KV host copy's pinning method (`cudaHostRegister` vs `cudaHostAlloc`). The fork's mapped-host registration path is unchanged; the T5810 config sets neither. |
| `STRATA_PCIE_BALANCE=1` | Per-layer PCIe balance. **CUDA only** (one GPU, no `--batch`, no `--pcie-frac`); inert on HIP. |
| `STRATA_ROCBLAS_TUNING=<file-or-dir>`, `STRATA_ROCBLAS_VERBOSE=1` | Use a measured rocBLAS solution table for the FP16 prompt GEMMs. Upstream ships a gfx103x table only; make your own with `tools/hip/tune_rocblas` for another card. No MI50 table exists. |
| `STRATA_HC_PERSIST=1` | Run the verifier's hyper-connection read as one persistent kernel (HIP, 80 resident blocks, two grid barriers instead of three launches). Upstream wrote it for 32-lane waves; this fork keeps logical wave32 on MI50's wave64. Untested on MI50. |
| `STRATA_SELECT_SIMT=1\|2` | The FP32 tiled block scorer instead of the tensor-core one; the comment covers "any HIP card". Its summation order differs, so output is not bitwise against the default. Untested on MI50. |
| `STRATA_SIDE_MIXER=N` | The side-projection q8_1 interleave copies. Upstream's last v0.1.45 commit requires two or more columns; `=2` on a 1-column window threw on Q2_0 packs. Leave unset. |

**Compiled out of the gfx906 build, or gated to other cards:** `STRATA_PF_F16` and `STRATA_PF_F16_BN` (the
gfx11 F16 matrix-core prompt path) are compiled out by this fork's fix `b1daaa28`, so setting them on an
MI50 keeps the int8 native kernels instead of launching a trapping kernel. `STRATA_MMQ_TAB` and
`STRATA_MMQ_DIRECT` sit behind the CUDA-only `STRATA_MMQ_TAB` CMake option, so the gfx906 engine has no
pointer-table MMQ to select. `STRATA_PROMPT_ATTN_Q4_TC` (RTX 20 / sm_75 tensor cores), `STRATA_RDNA2_SGEMM`
(gfx103x) and `STRATA_SM75_PERF` (Turing) do not apply to gfx906.

**Read by the HIP code but not validated on MI50:** `STRATA_QSA_SPLIT_ATTN` (split decode attention
through the int8 tensor-core kernel; upstream gates it to int8 KV with sm_80+ tensor cores),
`STRATA_SCORES_THREAD` (exact threaded scorer; upstream's defaults cover gfx1100 and gfx12), and
`STRATA_ATTN_V3`, `STRATA_ATTN_MERGE_V2`, `STRATA_Q2_WARP`, `STRATA_QIL`, `STRATA_XN_F16`,
`STRATA_GR_DOWN_TG`, `STRATA_GR_UP75`, `STRATA_TOPK_SPLIT`, `STRATA_TOPK_REG_MIN_BLOCKS` and the other
kernel-level switches. Do not turn them on for the live MI50 service without a numeric check first.

## Project background

This repository tracks upstream Strata through **v0.2.28-65 / `209be8e61`** while maintaining its own gfx906
compatibility and optimization work. The upstream project still excludes wave64; this fork's purpose is
to keep MI50 / MI60 usable as upstream evolves. It is not the upstream project's general NVIDIA/CUDA
release. Upstream source: [Niko1221/Strata](https://github.com/Niko1221/Strata). For architecture details,
compatibility limitations, source-sync validation, and reproducible evidence, start with the
[gfx906 development guide](docs/GFX906.md). The deployed workload observations above do not validate
newer source or establish a post-merge speedup. General upstream model choices, installation, MCP tools
and architecture explanations are in [MODELS](docs/MODELS.md), [INSTALL](docs/INSTALL.md),
[MCP_SERVER](docs/MCP_SERVER.md) and [HOW_IT_WORKS](docs/HOW_IT_WORKS.md); use this fork's MI50 instructions
rather than their RDNA wheel/prebuilt defaults.

## Where things are stored

- **Chats stay in the browser.** The Chat tab keeps conversation history, settings and the entered API key
  in local storage (`strata.*` keys), not in server files. Another browser or private session starts empty;
  clearing site data removes those chats. Image-input validation and encoder precision limits are
  recorded in [the gfx906 guide](docs/GFX906.md#experimental-hip-vision-on-v0139).
- **Launch settings stay in the checkout:** `strata-<model>.json`, `run-<model>.sh`,
  `strata-<model>.log`, and optionally `strata-<model>.shared-settings.json`. Do not publish API keys.
- **Model data stays outside the checkout by default:** `models/`, `packs/` and `mtp/` live in
  the sibling `Strata-data` directory, or the location selected with `--data-dir`. The original engineering
  tests used explicitly selected project-local data paths; updating the source does not require redownloading them.
- **The saved data-folder location on Linux** is `~/.config/strata/settings.json`.
  See [DETAILS](docs/DETAILS.md) for storage and migration behavior.

## Troubleshooting and benchmark reports

If gfx906 is rejected, confirm `--backend hip --experimental-gfx906`, the real compiled architecture,
and the system ROCm path; do not spoof a GPU or install RDNA wheels. If a pinned model/MTP revision
is unavailable, stop and verify its identity rather than replacing it with files from `main`.
Check disk/RAM/GPU availability before retrying; never stop another workload or delete unrelated models
to make room. A host ECC/MCE warning requires hardware investigation, not repeated model stress tests.

For other issues, use the [upstream troubleshooting guide](docs/TROUBLESHOOTING.md) and attach a
sanitized engine log. The [community benchmark guide](docs/COMMUNITY_BENCHMARKS.md) provides a report template;
state the fork/upstream commits, GPU architecture, exact weights, prompt and cache conditions, MTP settings,
and skipped tests. NVIDIA/RDNA benchmarks do not establish gfx906 speed or parity.

## Credits

Upstream Strata is maintained by [Niko1221](https://github.com/Niko1221/Strata). Qwen supplies the
[Qwen3.8-Flash-Next model](https://huggingface.co/Qwen/Qwen3.8-Flash-Next);
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) supplies the GSQ-RCO
GGUFs, and [UkisAI](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF) supplies
Swift 1.5. The engine uses [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp);
see [upstream credits and licenses](docs/DETAILS.md#credits-and-licenses) for additional acknowledgments.

## License

Strata is open source under the [MIT License](LICENSE). Third-party components and model files may carry separate licenses; see their respective notices and source pages.
