# Scream-P100-IQ

**Built on [Scream-P100](https://github.com/Megla123/Scream-P100) by [Megla123](https://github.com/Megla123) and contributors.**

**Update · 22 December 2026 · [v0.1.0-rc.2](https://github.com/Max1m929/Scream-P100-IQ/releases/tag/v0.1.0-rc.2) — faster Long (128K) decoding**

Long now reuses Q4_K scales, verifies Q5_K rows in pairs and checks up to three prompt-lookup guesses at once. No draft model required. In one 128,331-token development workload, decode rose from **42.27 to 53.09 tok/s**; total task time fell from 409.29 to 404.27 seconds because reading dominated. [Measurements and limitations](BENCHMARKS.md#rc2-long).

**Upgrading from RC1:** check out the new tag, rerun the build below and restart the launcher with `python run.py long` and your usual model arguments. Reuse the same verified weights and projector. Allow for additional GPU memory for verification windows. To roll back, check out `v0.1.0-rc.1` and rebuild.

An unofficial, experimental derivative of [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100) for **two Tesla P100 PCIe 16 GB** cards. Runs one specific 24.92 GiB Unsloth Mistral 5 Nano GGUF with all 14,336 routed experts split across both GPUs. No model files or binaries included. See [NOTICE](NOTICE.md).

**Credits:** Thanks to [Megla123](https://github.com/Megla123) and the Scream-P100 contributors for the native m5n engine and their work on Pascal. This independent IQ adaptation was developed with extensive AI assistance from GPT-6.3 Astra and tested on physical dual-P100 hardware. It is an experimental community project, with no guaranteed support or performance on other machines.

### Previous release: RC1

**RC1 — tested on Linux, two Tesla P100 PCIe 16 GB, 32 GiB host RAM.** Both profiles were rebuilt from the source ZIP in a fresh directory and Python environment on the development T5820. Both passed local GPU inference, prefix reuse, image recognition and a tool-call check. This is a same-machine smoke test, not yet an independent replication.

| Profile | Context configured | Fresh prompt | Prefill | Cached follow-up |
|---|---:|---:|---:|---:|
| Fast | 65,536 | 4,029 tokens | 378.7 tok/s | 0.49 s |
| Long | 131,072 | 4,029 tokens | 376.3 tok/s | 0.55 s |

Choose **Fast** for 64K or **Long** for 128K. The table measures a short input, not a full context. [Results, longer tests and limitations](BENCHMARKS.md).

Single user, one active conversation. No MTP, session parking, managed LAN proxy or automatic power adjustment in this edition.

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

If the pinned CPU llama and mtmd shared libraries are already built in `$LLAMA_DIR/build/bin`, set `BUILD_LLAMA=0`. Both CUDA binaries use the same local ggml-base library for dense weight and embedding conversion. The `long/` files overlay the common sources in a separate build directory.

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
# or, after stopping Fast:
# python run.py long "$MODEL" --mmproj /path/to/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
```

OpenAI-compatible endpoint `http://127.0.0.1:8099/v1`, model `scream-iq`, bearer `IQ_API_KEY`. Keep it local. Use `python bench.py` from a second shell with the same key and virtual environment. For a longer retrieval check use `python bench.py --records 10000`. Check the reported *fresh* tokens; repeated requests can hit the prefix cache. For independent runs restart the server. `bench.py` checks retrieval and a cached follow-up, not general model quality.

## Checks

Run `python tests/test_launcher.py` for the CPU-only launcher checks. To smoke-test the API from the same shell without copying a key, start the server in the background with `python run.py fast "$MODEL" &`, note its PID (`echo $!`), wait for readiness, then run `python bench.py`. Stop it before changing profiles. The hash check reads the whole model before startup.

**Thermal behavior:** the distributed launcher exits at 70 °C on either GPU. A different development build reached 71 °C in sustained testing on our machine. Short tests do not establish continuous operation. Verify cooling and monitor both cards. A refused connection after an exit is not necessarily a network problem.

## What to compare

[Local measurements and limitations](BENCHMARKS.md). For external reports please include GPU model and power limit, CPU, RAM, driver, profile, context, prompt length, actual fresh/cached tokens, output count, task correctness and total seconds. Paired IQ2 vs Q4 results on identical prompts are especially useful. Please omit API keys, private prompts and device identifiers.
