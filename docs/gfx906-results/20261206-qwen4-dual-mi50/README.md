# Dual-MI50 Qwen4-35B-A3B-UD-Q4_K_XL Deployment & Shared RAM N-Gram Proof (2026-12-06)

Hardware: Dell T5810, Xeon E5-1650 v3 (6C/12T Haswell AVX2), 107 GiB DDR4 ECC, 2x AMD Instinct MI50 32 GiB (`gfx906`).
Toolchain: `/opt/rocm-10.0/core-10.0` (ROCm 7.10, AMD clang 23.0.0git).
Engine: `build-q4lite-rocm10/strata` (`0.1.75.2`, SHA-256 `73e947280d6cd2d921bd8cf80bf95346d06060a553bb947d8da3f85d16638f76`), built from `origin/gfx906` commit `a60e1ca41` (`-DSTRATA_GEOMETRY=q4_lite -DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_PORTABLE=ON -DSTRATA_PREFILL_MMQ=OFF`).
Model: `unsloth/Qwen4-35B-A3B-GGUF` rev `85a51187d937d87d799be9a10fa30732ee31432c` (`UD-Q4_K_XL` trunk40 + `IQ4_NL` PLE/n-gram table + `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`).
Services: GPU 0 on `0.0.0.0:8081` (`run-qwen4-g0-8081.json`) and GPU 1 on `0.0.0.0:8082` (`run-qwen4-g1-8082.json`), both with `--max-context 262144 --kv int8 --prefill 2048 --no-prefill-borrow --mmap-experts --ple-io ram --ple-gguf /dev/shm/qwen4-35b-a3b-ple-iq4_nl.gguf --mtp .../mtp/rt --spec 4 --spec-min-p 0.5`.

## Shared RAM N-Gram Table Proof (`ple-vma-proof.txt`)

Both engine PIDs (`3150737` on GPU 0 `:8081`, `3150741` on GPU 1 `:8082`) map the identical `/dev/shm/qwen4-35b-a3b-ple-iq4_nl.gguf` inode (`17114`, `11,520,258,240` B, read-only `r--p`):

- `Size: 11,250,256 kB` (`10.73 GiB`)
- `Rss: 11,250,256 kB` per process
- `Pss: 5,625,128 kB` per process (exact 50.0% split = single 10.73 GiB physical RAM copy)
- `Shared_Dirty: 11,250,256 kB` (tmpfs shmem)
- `Private_Clean: 0 kB`, `Private_Dirty: 0 kB`
- Host RAM (`free.txt`): `19 GiB used / 107 GiB total`, `88 GiB available` with both 35B services loaded.
- GPU VRAM (`rocm-smi.txt`, `metrics-8081.json`, `metrics-8082.json`): `10,240 / 10,240` experts (100% resident in VRAM, `20,400 MiB` expert cache, `2,218 MiB` MTP, `2,924 MiB` engine free per card; `31.45 / 34.34 GB` reported by `rocm-smi`).

## Live HTTP Measurements (`http-bench.json`)

All requests used `temperature: 0`, `reasoning_effort: "off"`, non-streaming `/v1/chat/completions`, reading server-reported `timings` and `usage`.

| Workload | Result | Notes |
|---|---:|---|
| Solo decode (`:8081`, GPU 0, 256 tok) | **100.20 tok/s** (`2,553.7 ms`) | MTP `161/192` accepted (83.9%); `cached_tokens: 0` |
| Solo decode (`:8082`, GPU 1, 256 tok) | **99.50 tok/s** (`2,572.1 ms`) | Byte-identical output to `:8081`; MTP `161/192` |
| Simultaneous dual-MI50 decode (256 tok each) | **160.00 tok/s sum** (`80.50` + `79.50`), **140.09 tok/s wall** (`3.65 s`) | Two unique prompts sent simultaneously to `:8081` & `:8082` |
| Simultaneous cold prefill — **real** (`cached_tokens: 0`) | **1,074.9 tok/s** (`:8081`, 7,204 new tok) + **1,074.7 tok/s** (`:8082`, 7,985 new tok) = **2,149.6 tok/s sum** (**1,943.6 tok/s wall** over `7.82 s`) | Effective equals real (`cached_tokens: 0`) |
| Warm follow-up turn (`:8081`, 7,258 prompt = 7,235 reused + 23 new, `194.2 ms`) | **118.4 tok/s real** · **37,373.8 tok/s effective** | Effective rate is acceptance speed with 99.7% K/V reuse, not compute throughput |

## Evidence Files

- `ple-vma-proof.txt` — `/proc/<pid>/smaps` for `/dev/shm/qwen4-35b-a3b-ple-iq4_nl.gguf` on both PIDs.
- `http-bench.json` — verbatim HTTP responses, `usage`, and `timings` for all solo, simultaneous, and warm-turn runs.
- `metrics-8081.json`, `metrics-8082.json` — live `GET /metrics` snapshots.
- `free.txt`, `df.txt`, `rocm-smi.txt` — host RAM, `/dev/shm` + `/` disk, and dual-MI50 VRAM/temp snapshots.

## Limits

- Single-round measurements per workload (not multi-round median); greedy decoding (`temperature: 0`, `reasoning_effort: "off"`) only.
- Not measured: sampled decoding, `reasoning_effort: "high"/"xhigh"` long chains, full-262K-token fill, multi-slot `--batch > 1`, vision, long soak, or MI60 hardware.
