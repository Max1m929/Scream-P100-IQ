# Attribution and scope

RC3 extends RC2 with IQ kernel changes and optional Q8_0 K/V storage. Development and testing included AI assistance from OpenAI, DeepSeek and local Nano.

RC4 extends RC3 with opt-in token telemetry, cache diagnostics and an optional reasoning-token budget; raw generation parity to RC3 is documented in RC4.md. Development and testing included AI assistance from OpenAI, DeepSeek and local Nano.

RC2 Long incorporates list attention and indexer work from Megla123/Scream-P100 (1a8e78521, 2509e4fed), and adapts verification ideas from 4ef0efad9 to IQ formats. Kernel development included assistance from DeepSeek V4.1 Flash 1214.

Unofficial modifications; no upstream endorsement. See LICENSE for the upstream MIT notice (Niko1221, Strata contributors and Megla123). The parent project's [NOTICE.md](https://github.com/Megla123/Scream-P100/blob/db6cbea6a3170e1ffe17f9571a7781ed0fc19594/NOTICE.md) describes the independent m5n engine and q4e components.

- Source base: Megla123/Scream-P100 `db6cbea6a3170e1ffe17f9571a7781ed0fc19594`, engine-m5n only. Retained tokenizer, vision encoder, reference dumper and core engine code. Adapted server admission based on upstream #74, added local bearer authentication and excluded the power helper.
- Local changes: IQ1_S and IQ2-family resident expert kernels, tiled prefill, packed Q5_K shared projections and output, CPU dense staging, host exchange selection. Fast snapshot `8197ca4`; Long snapshot `89311cf` with packed GDP keys and adaptations of upstream `1a8e78521edda059ccae2ef91147157e596bb6a2` and `2509e4fed66b2a96edf1cabaf7f908bbd37152ba`. Local snapshot IDs are not public upstream references.
- IQ codebooks derived from ggml-common.h in ggml-org/llama.cpp `b8cf501a3b19f7c474770e1af8dc87d58af4f9de`. See [ggml authors' MIT license](engine-m5n/src/third_party/llama-LICENSE). llama.cpp libraries are built separately.
- Engineering references include Project Maya, Kmic-68 and Strata. The experimental draft engines are outside this source package.
- Mistral AI's weights and the Unsloth and ggml-org GGUF files are separate and subject to their own terms. See the [original model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

## Artwork

The banner and social preview use a stylized line drawing based on the product image in the [NVIDIA Tesla P100 PCIe datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-p100/pdf/nvidia-tesla-p100-PCIe-datasheet.pdf). Original product image © NVIDIA.
