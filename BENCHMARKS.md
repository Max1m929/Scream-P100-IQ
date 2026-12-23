# Benchmark notes

RC4 efficiency, real-repository and Harbor agent benchmarks and recommendations are in [RC4.md](RC4.md). RC3 measurements remain below.

## RC3

Combined = Precision; KV192 = Long. The public launcher stops at 70 °C.

Development-engine measurements on two Tesla P100 PCIe 16 GB cards at **125 W per card** (set and read back), CUDA 12.9, fixed lookup (3), with the same IQ weights as RC2. The monitored guard warns at 70 °C and stops at 73 °C. **RC2** is the reference engine/profile in every comparison below.

### Precision against the reference

- **Combined engine (RC3):** 128 prompt and 64 decode logit rows (192 MiB) and 64 generated token IDs were byte-identical to RC2. All checks passed.
- **KV192 (K/V in Q8_0, Ki in FP16, context up to 196,608):** at 4,103 input tokens, the 131,072 and 196,608 contexts produced byte-identical prompt and decode rows and IDs. Against RC2, both matched **127/127 labeled top-1** positions (mean KL 0.00037374, worst 0.00970588, delta NLL 0.00670733).
- The host-side KV codec matched the reference model on **227/227 rows** bit-for-bit for encode and decode; all eight CPU test groups passed.

These checks compare implementations on single fixtures. They do not establish quantization quality against FP16 weights or general model quality.

### Single-run screens (125 W per card, lookup 3)

Combined engine against RC2, one A/B pair:

| Measurement | RC2 | Combined |
|---|---:|---:|
| Prefill tok/s, 4,030 fresh tokens | 380.83 | 399.32 |
| Prefill tok/s, 16,413 fresh tokens | 372.15 | 390.44 |
| Logic decode tok/s | 50.88 | 51.94 |
| Agent elapsed, s | 9.12 | 8.91 |
| Editing elapsed, s | 7.29 | 7.15 |

Peak 60 °C; all checks passed.

KV192 sequential screen:

| Arm | Prefill tok/s (4,030 / 16,413 fresh) | Logic decode tok/s (tokens) | Agent / editing, s | Free MiB (reported) | Peak °C |
|---|---:|---:|---:|---:|---:|
| RC2 | 376.73 / 367.18 | 50.62 (1,583) | 9.23 / 7.34 | 320 | 53 |
| Q8, 128k | 386.48 / 376.67 | 50.68 (1,614) | 9.13 / 9.39 | 800 | 57 |
| Q8, 192k | 384.60 / 374.38 | 50.60 (1,614) | 9.13 / 9.43 | 374 | 59 |

Read, logic, tool-name and file checks passed. Editing latency regressed for Q8 in this screen.

### Guarded long tests: 128k and 192k

125 W per card, lookup 3. One run per arm.

| Profile | Fresh tokens | Prefill tok/s | First reply tokens / decode tok/s | Final cached | Wall s | Peak °C |
|---|---:|---:|---:|---:|---:|---:|
| RC2 131072 | 128,331 | 328.65 | 355 / 53.51 | 129,048 | 406.03 | 64/64 |
| Q8 131072 | 128,331 | 338.06 | 303 / 55.58 | 129,091 | 395.51 | 64/65 |
| Q8 196608 | 192,474 | 327.78 | 326 / 52.38 | 193,251 | 604.50 | 64/65 |

All three started with cache_n = 0 and returned the exact early, middle and late facts; the tool update was verified by file readback, followed by the exact final reply. The fixture used 551 / 551 / 827 synthetic modules. The 192k run read 192,474 fresh tokens, **not** a full 196,608-token context; follow-up first delta on that run was 0.637–0.703 s. Output lengths differ; one invalidated harness attempt is excluded.

### 64k prompt with equal output budget

Identical 276-module prompt, 64,406 fresh tokens, 2,048-token output budget, one paired run; both exact recall and file readback passed, peak 63/64 °C.

| Profile | Prefill tok/s | Decode tok/s (generated tokens) | Final cached | Elapsed s |
|---|---:|---:|---:|---:|
| RC2 128k | 338.59 | 55.86 (620) | 65,353 | 208.51 |
| Q8 192k | 348.76 | 55.70 (500) | 65,208 | 200.42 |

Elapsed time was 3.88% lower for Q8 in this single pair; generated lengths differ. An earlier RC2 trial that stopped at the 384-token cap with no visible answer is excluded.

### Soak

KV192 soak at 125 W per card: the vision check passed; 1,807.33 s after vision, **70/70** checks had passed (24 logic, 23 SQL, 23 read), with peaks of **65/66 °C**. The event log shows three observe events and no warning or safety stop.

### Limits

- All figures are development-engine measurements on synthetic fixtures, not independent tests of the public archive or general-purpose quality.
- Parity checks cover one fixture each; long and 64k results are single runs per arm with differing output lengths.
- Repeated synthetic structure makes these retrieval and edit results workload-specific; they do not predict arbitrary 196k prompts.
- Q8 parity against RC2 compares two implementations; it does not measure the quality delta versus FP16 or other quantizations.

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
