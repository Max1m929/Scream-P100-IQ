# Scream-P100-IQ

![Scream-P100-IQ — Mistral 5 Nano on two Tesla P100 16 GB cards. 95B parameters, 128K context, 32 GB system RAM.](assets/banner.png)

[![Release: RC4](https://img.shields.io/badge/pre--release-RC4-2463a0)](https://github.com/Max1m929/Scream-P100-IQ/releases/tag/v0.1.0-rc.4)
[![CUDA 12.9](https://img.shields.io/badge/CUDA-12.9-49761c)](#build)
[![Pascal sm_60](https://img.shields.io/badge/Pascal-sm__60-46586a)](#tested-hardware)
[![License: MIT](https://img.shields.io/badge/license-MIT-6c47a8)](LICENSE)

Run **Mistral 5 Nano 95B** locally on two 16 GB Tesla P100s. This independent adaptation of **[Scream-P100](https://github.com/Megla123/Scream-P100) by [Megla123](https://github.com/Megla123) and contributors** keeps all 14,336 routed experts in GPU memory. Tested on a Dell workstation with 32 GB of system RAM.

**[Quick start](#quick-start) · [Download RC4](https://github.com/Max1m929/Scream-P100-IQ/releases/tag/v0.1.0-rc.4) · [RC4 notes](RC4.md) | [Benchmarks](BENCHMARKS.md) · [Original engine](https://github.com/Megla123/Scream-P100)**

| Decode | Prefill | Fresh input | System RAM |
|:---:|:---:|:---:|:---:|
| **52.38 tok/s** | **327.78 tok/s** | **192,474 tokens** | **32 GB** |

One RC3 Long development run at 125 W per card. The 196,608-token window includes prompt and output. Rates depend on workload and cache reuse.

## What's new in RC4

RC4 adds opt-in inference telemetry and optional reasoning budgeting to the RC3 Long engine:

- Exact generated-token accounting as `usage.completion_tokens_details`: reasoning, answer, tool and control tokens, plus `timings.token_ms` and per-phase cache diagnostics. Counterexamples and limits are documented in [RC4.md](RC4.md).
- Optional `reasoning_budget` (integer, smaller than `max_tokens`; not supported with images in this prototype): when reasoning tokens reach the cap, the server forces an end-of-thinking continuation and keeps the remaining budget for answer/tool tokens. Recommended default remains `reasoning_effort: "low"` in the client; 256/512 budgets are opt-in, and a small Harbor agent benchmark showed Budget 256 can cause incomplete tool loops.
- `IQ_RC4_DIAG=0` returns the RC3 response shape and `M5N_CACHE_META=0` keeps the old `RESUME` line. With diagnostics off, RC4 raw logits and token IDs matched RC3 byte-for-byte on the GPU parity fixture.

The launched engine still defaults to `M5N_EFFORT=high` for compatibility; the harness should send `reasoning_effort: "low"` explicitly for routine work. RC4 Long keeps the RC3 192k Q8 configuration; Fast and Precision are unchanged in scope.

## What's new in RC3

| Profile | Window | K/V cache | Choose it for |
|---|---:|---|---|
| Fast | 65,536 | FP16 | Shorter sessions with the original Fast engine |
| Precision | 131,072 | FP16 | RC2-style cache precision with faster IQ kernels |
| Long | 196,608 | Q8_0 | Larger projects; indexer keys stay FP16 |

Precision and Long use coalesced expert reads, revised IQ unpacking, shared-memory swizzling and fixed three-token prompt lookup. The model weights are identical. Precision matched RC2 logits byte for byte on the parity fixture. Long uses a lossy cache: it matched 127/127 top choices on a separate fixture but changed logits.

On the same 64,406-token task, Long took 200.42 s versus 208.51 s for RC2, with fewer generated tokens. German editing took **9.43 s versus 7.34 s** in the short screen. These are single comparisons. [Measurements and limitations](BENCHMARKS.md#rc3).

**Upgrading from RC3:** Rebuild from a clean checkout. RC4 adds telemetry and optional `reasoning_budget`; the launcher still starts `long` at 192K Q8. For the previous release, rebuild [RC3](https://github.com/Max1m929/Scream-P100-IQ/releases/tag/v0.1.0-rc.3) separately. Reuse the same weights and projector.

## Why an IQ adaptation?

The original Nano engine targets a larger MXFP4 model. We wanted to run Nano on a workstation with less host RAM and no reliable direct GPU peer access.

| | [Upstream Nano at our starting revision](https://github.com/Megla123/Scream-P100/tree/db6cbea6a3170e1ffe17f9571a7781ed0fc19594/engine-m5n) | Scream-P100-IQ |
|---|---|---|
| Model file | MXFP4, ~55.8 GiB | Unsloth mixed IQ, 24.92 GiB |
| Routed experts | Staged from host memory | Split across both GPUs, fully resident |
| Hardware focus | Pascal systems | Dual P100 PCIe 16 GB, 32 GB host RAM tested |

The smaller model uses more aggressive quantization. Matching results between IQ kernels does **not** establish equal model quality to MXFP4 or Q4.

## Tested hardware

| Component | Development system |
|---|---|
| Workstation | Dell Precision T5820 · Intel Xeon W-2125 |
| GPUs | 2 × Tesla P100 PCIe 16 GB · Pascal sm_60 · 125 W each |
| Memory and storage | 32 GB DDR4-2400 · SATA SSD |
| Software | Linux x86_64 · CUDA 12.9 · GCC 13 |

## Quick start

Run one profile at a time. The release contains source code; obtain the [weights](#weights) separately.

```bash
git clone --branch v0.1.0-rc.4 https://github.com/Max1m929/Scream-P100-IQ.git
cd Scream-P100-IQ
```

[Build both profiles](#build) → [Get the exact GGUF](#weights) → [Run locally](#run-locally) → [Check the API](#checks).

## Build

Run these commands from the repository root. No elevated privileges are required for the build.

Linux x86_64, Bash, Git, CMake, GCC/G++ 13, CUDA Toolkit 12.9 with cuBLAS and a compatible driver, Python 3.12 with venv. CUDA 13 cannot compile sm_60. Use a short path without spaces. Keep the llama.cpp checkout and its build directory in place.

```bash
git clone --no-checkout https://github.com/ggml-org/llama.cpp.git ../llama-iq
export LLAMA_DIR="$(realpath ../llama-iq)"
git -C "$LLAMA_DIR" checkout --detach b8cf501a3b19f7c474770e1af8dc87d58af4f9de
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "$LLAMA_DIR/gguf-py" jinja2
NVCC=/usr/local/cuda-12.9/bin/nvcc bash build.sh
```

If the pinned CPU llama and mtmd shared libraries are already built in `$LLAMA_DIR/build/bin`, set `BUILD_LLAMA=0`. All three CUDA binaries use the same local ggml-base library for dense weight and embedding conversion. Precision overlays the common sources with `precision/`; Long then applies `long/`. Each has its own build directory.

## Weights

Obtain the model separately under its publisher's terms. No automatic download. The loader is specialized; other quants, repacks and different filenames with different hashes are unsupported.

- [Unsloth UD-IQ2_XXS, exact revision](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/230bd63684ec5070de38c6feecec8ce2767de429/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf) - 26,760,020,512 bytes. SHA256 `72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839`.
- [Optional CPU vision projector Q8_0](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) - SHA256 `8684b6ce25ab0206fb4fdcf61d491ad9ae9d685c5f0282b580aee67778061345`.

## Run locally

Use `nvidia-smi -L` to get two full UUIDs. The launcher checks both cards, requires at least 15,000 MiB free and a starting temperature below 50 C, and refuses power limits above 125 W. It polls during service and stops at 70 C or on sensor failure. It does not set power limits. Ensure sufficient airflow for passive cards. Only a few hundred MiB of VRAM may remain. Direct peer access and its probe are disabled. The prefill path still calls CUDA's cross-device copy API; transport depends on the driver and topology.

```bash
export CUDA_VISIBLE_DEVICES='GPU-REPLACE-FIRST,GPU-REPLACE-SECOND'
export IQ_API_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
export MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
python run.py fast "$MODEL" --verify-only
python run.py fast "$MODEL"
# Alternatives, one at a time, after stopping Fast:
# python run.py precision "$MODEL"
# python run.py long "$MODEL" --mmproj /path/to/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
```

OpenAI-compatible endpoint `http://127.0.0.1:8099/v1`, model `scream-iq`, bearer `IQ_API_KEY`. Keep it local. Use `python bench.py` from a second shell with the same key and virtual environment. For a longer retrieval check use `python bench.py --records 10000`. Check the reported *fresh* tokens; repeated requests can hit the prefix cache. For independent runs restart the server. `bench.py` checks retrieval and a cached follow-up, not general model quality.

## Checks

Run `python tests/test_launcher.py` for the CPU-only launcher checks. To smoke-test the API from the same shell without copying a key, start the server in the background with `python run.py fast "$MODEL" &`, note its PID (`echo $!`), wait for readiness, then run `python bench.py`. Stop it before changing profiles. The hash check reads the whole model before startup.

**Thermal behavior:** the distributed launcher exits at 70 °C on either GPU. A different development build reached 71 °C in sustained testing on our machine. Short tests do not establish continuous operation. Verify cooling and monitor both cards. A refused connection after an exit is not necessarily a network problem.

## What to compare

[Local measurements and limitations](BENCHMARKS.md). For external reports please include GPU model and power limit, CPU, RAM, driver, profile, context, prompt length, actual fresh/cached tokens, output count, task correctness and total seconds. Paired IQ2 vs Q4 results on identical prompts are especially useful. Please omit API keys, private prompts and device identifiers.

## Architecture

![The local API feeds a native CUDA engine with mixed IQ weights and optional CPU vision. Two 16 GB P100s exchange results through host memory.](assets/architecture.png)

## Features and limits

- Text generation, tool calls, prefix reuse and optional CPU vision through an authenticated loopback API.
- Single user and one active conversation. No MTP head, session parking, managed LAN proxy or automatic power adjustment in this release.
- Only the pinned Nano GGUF is supported. Long-context retrieval checks cover specific tasks, not all reasoning or coding workloads.

## Roadmap

- Replicate the benchmarks on other dual-P100 machines.
- Evaluate bounded session parking and dynamic KV allocation.
- Compare quantizations on identical coding and reasoning tasks.

## Credits and license

Thanks to **[Megla123](https://github.com/Megla123) and the [Scream-P100 contributors](https://github.com/Megla123/Scream-P100)** for the native m5n engine and their work on Pascal. [Support Megla123 on Ko-fi](https://ko-fi.com/megla123).

This unofficial community adaptation was developed with extensive AI assistance from GPT-6.3 Astra and DeepSeek V4.1 Flash 1214. Development builds were tested on physical dual-P100 hardware. [MIT license](LICENSE) · [Attribution and source revisions](NOTICE.md). Model weights and the vision projector have separate terms.
