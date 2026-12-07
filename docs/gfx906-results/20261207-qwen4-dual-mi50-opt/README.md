# 2026-12-07 — Dual-MI50 Qwen4-35B-A3B-UD-Q4_K_XL Optimization & DFlash2 Evidence

Live HTTP measurements and kernel proofs on T5810 (`2x` AMD Instinct MI50 32 GiB `gfx906`, Xeon E5-1650 v3 6C/12T, 107 GiB RAM, ROCm 7.10 `/opt/rocm-10.0/core-10.0`) serving `Qwen4-35B-A3B-UD-Q4_K_XL` on independent GPU 0 (`0.0.0.0:8081`) and GPU 1 (`0.0.0.0:8082`).

## Artifacts in this directory

- `sha256.txt` — SHA-256 digests of `build-q4lite-rocm10/strata` (`b16fa86f…`), `qwen4-35b-a3b-dflash2.q4_0-selq4.pack` (`d6676db4…`), and `terminal/tools/hip/gfx906-rocblas-5.6.0.8d1ae90eff7-f16c.txt` (`85c55c7a…`).
- `http-bench.json` — raw server-reported `usage` and `timings` payloads across all live HTTP workloads (`temperature: 0`, `reasoning_effort: "off"`).
- `runtime-proof.txt` — `/proc/<pid>/cmdline`, `taskset -pc` disjoint CPU affinity (`0` vs `3`), `/proc/<pid>/smaps` shared `/dev/shm/qwen4-35b-a3b-ple-iq4_nl.gguf` (`Rss = 11,250,256 kB`, `Pss = 5,625,128 kB`), `free -h`, and `rocm-smi`.
- `conv-cache-8081.log` — live Conversation Cache RAM park/restore log (`restored 10939 tokens (live) in 28.9 ms`).
- `metrics-8081.json`, `metrics-8082.json` — live `/metrics` snapshots from both services.

## Summary of measured live HTTP results

| Workload | Measured Rate | Notes |
|---|---:|---|
| Solo decode — C++17 SPSC (256 tok, DFlash2 `spec=8`, `conf=0.55`) | **137.60 tok/s** (`:8081`) · **138.50 tok/s** (`:8082`) | Byte-identical outputs (`sha=00bb5ef0d09c`) |
| Solo decode — prose (256 tok) | **111.20 tok/s** (`:8081`) · **111.40 tok/s** (`:8082`) | Byte-identical outputs (`sha=6aa554bd3412`) |
| Simultaneous dual-MI50 decode (Python + Rust, 256 tok each) | **256.40 tok/s sum** (`113.70 + 142.70`) · **200.13 tok/s wall** (`2.56 s`) | Disjoint physical CPU cores (`0-2,6-8` vs `3-5,9-11`) |
| Simultaneous dual-MI50 decode (matched SPSC, 256 tok each) | **225.10 tok/s sum** (`109.00 + 116.10`) · **188.43 tok/s wall** (`2.72 s`) | Fresh unique prefixes (`cached_tokens: 0`) |
| Solo cold prefill — 1-chunk 8K (`7,919` new tok, `cached_tokens: 0`) | **1,528.3 tok/s real** (`5,181.5 ms`) | Exact needle recall (`MI50-1CHUNK-1500-PASS`) |
| Simultaneous dual-MI50 cold prefill — 1-chunk 8K (`7,917` new tok each) | **1,527.0 + 1,515.8 = 3,042.8 tok/s sum** · **2,957.2 tok/s wall** (`5.35 s`) | `cached_tokens: 0`, 99.5% dual-GPU scaling |
| Solo cold prefill — sustained multi-chunk (`11,242` / `22,545` new tok) | **1,491.7 tok/s real** (11K) · **1,492.5 tok/s real** (22.5K) | Exact needle recall (`MI50-PREFILL-1500-OK`, `MI50-16K-SUSTAINED-OK`) |
| Warm Turn 2 after Conversation Cache RAM restore (`10,967` = `10,939` reused + `28` new in `250.0 ms`) | **112.0 tok/s real** · **43,868.0 tok/s effective** (acceptance speed only, not compute throughput) | Restored `10,939` tokens from host RAM in `28.9 ms` after intervening conversation; decode `125.80 tok/s` |
