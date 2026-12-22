# Benchmark notes

## RC2 Long

22 December 2026 · Dell T5820, 32 GiB host RAM, two Tesla P100 PCIe 16 GB at 125 W each. These are **development engine** measurements with a private serving wrapper, not independent tests of the downloadable source archive. Same IQ weights, 131,072 configured context, host exchange. The public launcher retains its 70 °C cutoff; the monitored development service used a 73 °C cutoff.

| Workload | Previous Long | RC2 Long |
|---|---:|---:|
| Multi-file agent, mean elapsed | 10.835 s | 9.100 s |
| German editing, mean elapsed | 9.228 s | 7.293 s |
| 128,331 fresh prompt tokens, prefill | 328.13 tok/s | 330.21 tok/s |
| First 355 output tokens, decode | 42.27 tok/s | 53.09 tok/s |
| Entire long-context task | 409.29 s | 404.27 s |

Agent and editing: four runs per configuration across two loads in mirrored order. Fixed lookup, adaptive controller off. The agent read and edited three files and verified the result. All 24 agent runs across six configurations passed. Long-context figures compare two individual runs, not a paired average. The newer run accepted 91 of 132 guesses, reducing generation windows from 354 to 263. The **25.6% throughput increase** applies to this answer; elapsed time for the entire project fell by **1.2%**. Gains depend on repeated text. Incorrect guesses cost time.

The selected engine passed 65/65 tasks (22 logic, 22 SQL, 21 retrieval) in 1,807 seconds, with peak temperatures of 66/68 °C. In the long test it retrieved early, middle and late facts, issued the expected tool call and reused 129,048 tokens on the final turn. Short forced-draft tests matched reference token IDs and comparable logits for accepted, mixed and rejected drafts. These checks do not establish parity with higher-precision weights.

## Packaged RC1 smoke test — 21 December 2026

Original tested ZIP SHA-256: `fcdbfc1d83b23dd90f8b518fec8dcc912581300abf49b42f23bae87a0f0e3e72`. This documentation refresh changes the archive hash, not the tested source code. We extracted it into a fresh directory on the same T5820, cloned the pinned llama.cpp revision from a local Git mirror, built its CPU libraries and both sm_60 targets, and created a fresh Python virtual environment. Both GPUs were limited to 125 W. Each profile was loaded separately with the Q8_0 projector.

| Profile | First call | Prefill tok/s | Decode tok/s | Follow-up | Reused / new |
|---|---:|---:|---:|---:|---:|
| Fast | 11.461 s | 378.68 | 51.09 | 0.488 s | 4,068 / 11 |
| Long | 11.663 s | 376.25 | 44.32 | 0.552 s | 4,068 / 11 |

One run each, 4,029 fresh input tokens, 40 generated tokens on the first turn and 13 on the second. Both returned R716 then 716. Both identified a red rectangle on the left and a blue circle on the right, emitted a lookup call with id R716 and shut down cleanly. The tool test checks call generation, not execution. Only the two text requests are part of `bench.py`. The table excludes build and startup. No long-run throughput or cross-quant quality claim follows from these short outputs.

## Development measurements - 21 December 2026

Dell T5820, Xeon W-2125, 32 GiB host RAM, two P100 PCIe 16 GB, 125 W each, CUDA 12.9. No speculative decoding. Token rates below are engine-reported; elapsed request times exclude model loading. Short comparison: Fast/Long/Long/Fast, two runs per profile, 512-token chunks, temperature 0, seed 71, low effort.

| Test | Fast 65536 | Long 131072 |
|---|---:|---:|
| Read 4,029 fresh tokens, tok/s | 372.67 | 370.15 |
| Logic decode, tok/s | 54.97 | 45.89 |
| SQL decode, tok/s | 55.27 | 45.95 |
| Logic + SQL elapsed, s | 65.97 | 78.79 |
| Small isolated read/edit/test task, s | 2.92 | 3.32 |

Long: one synthetic project of 551 generated Python packages, 128,331 fresh tokens, tool schema present from the start. 328.13 tok/s prefill, 42.27 tok/s decode, first visible answer at 399.61 s. Correct retrieval at three positions and verified configuration edit. Total 409.29 s. Repeated structure is not an arbitrary production repository.

## How good is the quant?

We do not know the quality delta versus Q4 or MXFP4. Comparing CUDA logits to a CPU runtime using the **same quant** tests implementation agreement, not quantization loss. An earlier IQ5 build agreed on 21/22 top-1 prompt positions, far too few to establish quality. The 255 Python checks exercised **one** interval-merging function. The 20 SQLite fixtures tested **one** SQL answer.

Eight local logic prompts across three task families, one trial each, high effort, temperature 0, seed 71, 60,000 output limit, no tools. Strict matching of JSON fields and values: Nano 7/8 in 33:44, Swift Qwen4 5/8 in 2:30. Nano hit the output limit with one empty answer. Different models, quantizations and reasoning settings relative to each developer's recommendations. These results do not rank the models generally. See `tests/logic/` for the questions, independent answer generator and key.

For a matched Q4 test use identical prompt wording, reasoning level, decoding settings, stopping rules and tool access. Record all attempts including failures. Do not mix developer numbers, best runs and independent replications.
