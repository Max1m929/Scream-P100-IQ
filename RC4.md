# RC4 efficiency prototype

This branch adds opt-in engine telemetry, cache diagnostics and a reasoning-token budget to the RC3 Long engine/server. Production RC3 remains the released and deployed configuration.

## API additions

- Request field `reasoning_budget`: optional integer with `0 <= reasoning_budget < max_tokens` (string integers accepted, booleans rejected). It caps generated reasoning text tokens; the remaining max_tokens stay reserved for answer/tool tokens. Images are rejected with reasoning_budget in this prototype.
- `usage.completion_tokens_details`: mutually exclusive `reasoning_tokens`, `answer_tokens`, `tool_tokens`, `control_tokens`, summing to `completion_tokens`. `[THINK]` is counted in reasoning; `[/THINK]` and EOS are control tokens. `reasoning_tokens` includes the marker; the budget counts reasoning text tokens without the marker.
- `timings.tokens`: same exact counters as completion_tokens_details.
- `timings.token_ms`: milliseconds from engine request start to first token, first reasoning token, first visible content/tool and end of reasoning.
- `timings.phases`: one entry per native GEN phase with n, prompt_n, cache_n, prompt_ms, decode_ms, finish.
- `timings.cache`: optional RESUME diagnostics per phase: restored, matched, snapshot_pos, snapshots_left, held, fallback.
- `timings.reasoning_budget`, `timings.forced_think_end`: applied budget and number of forced THINK_END transitions.

## Diagnostics switches

- `IQ_RC4_DIAG=0` (server): disables counters, omits all extra usage/timings fields, rejects reasoning_budget with HTTP 400. The response shape and engine command sequence match RC3.
- `M5N_CACHE_META=1` (native engine): enables extended RESUME fields. Without it the wire line is exactly the RC3 line `RESUME <restored>`.
- `M5N_CACHE_META=0` and `IQ_RC4_DIAG=0` were used in the raw parity run.

## Budget mechanism and limits

The server sends STOP when reasoning text tokens reach the budget, waits for the native DONE, appends `[/THINK]` to the continuation prompt, and sends a second GEN with the remaining max_tokens. The first phase is capped at min(max_tokens, reasoning_budget + 32) to protect the answer reserve. A native in-flight window can overshoot by a few tokens before STOP is observed; measured overshoot on real Nano was one reasoning text token. Only one forced transition is enforced; a model restarting reasoning in the continuation is counted but not cut again.

## Verification evidence

### CPU tests (8 groups, all PASS)

Command on T5820 with CUDA_VISIBLE_DEVICES='' and pinned GGUF header only:

    cd ~/m5n-lab/rc4-branch/engine-m5n/serve
    # tests copied under ~/m5n-lab/rc4-branch/tests

The 8 test groups cover Parts accounting, budget parsing, non-streaming budget, non-streaming without budget, zero budget, streaming budget, cache/timing fields and RC3-equivalence with diagnostics off. The last group loads the original RC3 server and compares engine commands, non-streaming choices/usage/timings and normalized streaming events.

### GPU telemetry/budget qualification (isolated window 23 Dec 2026)

Budgets 4, 16 and 64 on real Nano with max_tokens 384 and low effort all ended with finish stop and non-empty answers. Completion details including the T_THINK marker were reasoning/answer/control = 6/62/1, 18/66/1 and 66/66/1 (at most one reasoning text token over budget). A real tool request returned one tool call with reasoning=48, tool=15, control=2, answer=0 and completion=65. A repeated short deterministic prompt reported matched=24, restored=0, snapshot_pos=-1, fallback=true, demonstrating snapshot-gap fallback. DIAG=0 and restored RC3 produced the same deterministic message, reasoning text and 27 completion tokens.

### Raw logit and token-ID parity (isolated windows 23 Dec 2026)

Both binaries ran the same 4103-token prompt with 64 generated tokens, ctx 196608, last=128 and M5N_GEN_LOGITS=1, both cards at 125 W with guard and RC3 restored after each window. RC4 ran with M5N_CACHE_META=0 and IQ_RC4_DIAG=0.

Tested both the prototype binary m5n-rc4dev (sha256 13ce13b8e10def48ac2f4efd76fa0f91a59774a11ec8a97b44f0e0129ed81bea) and the branch build m5n-rc4branch (sha256 2d412cb76a5ef6a15edbc93eb35756f6c423adabda18ce0a2b131f444e5b0f7b) against qualified RC3 m5n-rc3kv192 (sha256 a052df1c3cd8ae1802ca43babf178f4921df62030f4d0ef25fb77e93ba13a583).

Results for both comparisons, byte-identical:

- out_tokens.bin: 256 bytes, sha256 eddfb068391c2504a9cafbd2436418cc7d64fa779d70b6be28162215f0c0ac68 (64 IDs)
- logits.bin: 134217728 bytes, sha256 afe6b121323e23834c3d7d66d20eb784fdbdd037e91b3459f7a9b53eb5ac9b40 (128 prompt rows)
- gen_logits.bin: 67108864 bytes, sha256 ec053dc8aaac13b24c12bf8d5f8782a2ea835640c51efee3a2b641a4827a59a6 (64 decode rows)

Total compared: 50,331,648 FP32 logits plus 64 token IDs. Peak temperatures 42/44 C. Production RC3 Long was restored and verified after both windows (196608 context, native vision, 125 W per card, NRestarts=0).

## Low / High / reasoning-budget benchmark (23 December 2026)

### Setup

- Integrated branch server and binary: m5n_server.py from branch fb209ae and m5n-rc4branch (sha256 2d412cb76a5ef6a15edbc93eb35756f6c423adabda18ce0a2b131f444e5b0f7b), context 196608, two P100 at 125 W under the 70 C warning / 73 C cutoff guard.
- Fixed tasks (6 request groups, 18 requests total), temperature 0, seed 71, max_tokens 3072, one run per arm:
  - py_trace: Python list/alias trace, exact JSON comparison
  - sql_query: SQLite query, executed against 20 in-memory test datasets
  - merge_intervals: generated Python function executed against 5 assertions in an isolated subprocess
  - tool_shipping: choose update_shipping vs cancel_order and supply exact arguments
  - long_read: 240-line synthetic project archive (7719 rendered prompt tokens), exact release code
  - long_followup: same conversation with historical reasoning replayed, exact build id
- Arms:
  - low: reasoning_effort=low, no budget
  - high: reasoning_effort=high, no budget
  - budget128: reasoning_effort=high, reasoning_budget=128

### Results

| Arm | Correct | Total wall s | Completion tokens | Reasoning | Answer | Tool | Control |
|---|---:|---:|---:|---:|---:|---:|---:|
| low | 6/6 | 55.91 | 1918 | 1482 | 388 | 36 | 12 |
| high | 6/6 | 102.33 | 4346 | 3913 | 385 | 36 | 12 |
| budget128 | 5/6 | 40.11 | 982 | 534 | 403 | 36 | 9 |

Per-task wall seconds (low / high / budget128):

| Task | low | high | budget128 |
|---|---:|---:|---:|
| py_trace | 8.28 | 26.38 | 4.06 (wrong answer) |
| sql_query | 18.84 | 44.92 | 6.69 |
| merge_intervals | 5.32 | 5.63 | 3.85 |
| tool_shipping | 1.55 | 1.96 | 1.96 |
| long_read | 21.19 | 22.04 | 22.15 |
| long_followup | 0.74 | 1.41 | 1.41 |

Observations:
- Low matched High on all six tasks while using 45.4 % less total wall time and 55.9 % fewer completion tokens in this suite. Most of the difference came from py_trace and sql_query, where High generated 1293 vs 345 and 2246 vs 854 reasoning tokens.
- Budget128 was fastest but produced a wrong py_trace answer: it returned x/y/z as [[1,3,6],[2,4]], [[1,3],[2,4],[5]], [[1,3],[2,4],[5]] instead of the reference with x [[1,3,6],[2]], y/z [[1,3,6],[2,4],[5]]. Quality dropped from 6/6 to 5/6; 128 is not a safe default on this evidence.
- Tool calls were correct in all three arms (update_shipping with ORD-1042, DHL, 00340434161094042557). The initial benchmark grader required finish stop and marked tool_calls false; the stored results were regraded accepting finish tool_calls. All three tool results are correct.
- The budget arm used 130-131 reasoning tokens (including the THINK marker) against budget 128: about one to two text tokens over the cap before STOP took effect.

### Cache behavior

- long_read first request: 7719 fresh prompt tokens, no cache. long_followup immediately after: prompt_n=20, cache_n=7757 (low) or 7777 (high/budget), restored=7757/7777, fallback=false, wall 0.74/1.41/1.40 s. This confirms historical reasoning replay preserves the prefix and continuation is cheap when the held conversation is already a strict prefix (snapshot_pos=-1 because no rewind was needed).
- Short unrelated tasks mostly reported fallback=true with restored=0: their matched prefix was smaller than the held conversation and no snapshot existed at or before the match. This confirms that short prompts can pay a full re-read even when they share some tokens.
- Budget arm py_trace used two phases and showed restored=222 for the continuation (the generated prefix was reused).

### Limits

- Small fixed synthetic suite, one deterministic run per arm, seed 71, temperature 0; not an independent benchmark and not evidence of general quality.
- One budget value (128), no multiple seeds; results cannot be generalized to Harbor or arbitrary coding work.
- The build-server cleanup race caused the automatic restore guard to check before VRAM was released; the restore script now waits for >14500 MiB free, and production was restored manually and verified (196608, native_vision, 125 W, idle, NRestarts=0). No production configuration was changed.

### Recommendations for Harness .29.5

- Default reasoning_effort=low for routine coding, data extraction, retrieval and standard tool calls. Low preserved 6/6 here and saved about 45 % wall time versus High.
- Use high (or max) deliberately for difficult reasoning tasks and when Low returns an incorrect result; do not switch effort mid-conversation, because the early template prefix change can invalidate the cache.
- Replay historical reasoning_content as before for prefix cache reuse; do not strip it blindly.
- Treat reasoning_budget as opt-in/experimental in this version. Avoid budget128 as a default; if used, validate on the task class and retry with Low/High on failure. A later benchmark should compare 256/512 budgets.
- Use usage.completion_tokens_details and timings.token_ms/cache to monitor actual reasoning, answer, tool and cache costs.

### Recommended RC4 release configuration

- RC4 Long 192k Q8 profile, host exchange, lookup 3, M5N_SNAPS=2, M5N_CHUNK=512, 125 W per card, 70 C warning / 73 C cutoff.
- Enable telemetry with IQ_RC4_DIAG=1 and M5N_CACHE_META=1; keep engine default effort high for backward compatibility and have Harness request low explicitly.
- Keep reasoning_budget opt-in (not a default) until broader task and seed coverage, including vision requests where budget is currently rejected.

## Repository benchmark with two seeds and budgets 256/512 (23 December 2026)

Setup: actual public repository files at commit 30ea538 (README.md, BENCHMARKS.md, run.py, build.sh, tests/test_launcher.py), 5 request groups per seed (repo_config, repo_fix with an injected run.py lookup bug, repo_tool with read_file/write_file, long_read over a 26324-char/7671-token actual-file archive, long_followup in the same conversation with historical reasoning replayed). Integrated branch server and m5n-rc4branch (sha256 2d412cb7...). Temperature 0.2, top_p 0.95, max_tokens 3072, seeds 71 and 117, 4 arms, 40 requests total, one run per arm/seed/task.

| Arm | Correct | Total wall s | Completion | Reasoning | Answer | Tool | Control |
|---|---:|---:|---:|---:|---:|---:|---:|
| low | 10/10 | 69.52 | 776 | 653 | 75 | 28 | 20 |
| high | 10/10 | 133.68 | 4070 | 3948 | 74 | 28 | 20 |
| budget256 | 10/10 | 83.71 | 1481 | 1363 | 74 | 28 | 16 |
| budget512 | 10/10 | 98.67 | 2270 | 2150 | 74 | 28 | 18 |

- Low was 48.0 % faster than High and used 80.9 % fewer completion tokens, with all 10/10 checks passing across both seeds.
- Budget256 was 37.4 % faster than High (63.6 % fewer completion tokens) and also scored 10/10.
- Budget512 was 26.2 % faster than High (44.2 % fewer completion tokens) and scored 10/10.
- Budget256 forced the reasoning transition on repo_config and repo_fix for both seeds; budget512 forced it on repo_fix for both seeds. All forced requests finished stop with non-empty correct answers. The reasoning category (including the THINK marker) was up to 7 text tokens over the requested cap before STOP took effect; answer reservation still held.
- Low was the fastest arm overall on this small repo suite, even faster than the capped High arms; the caps remain useful safety limits when High is deliberately selected.
- Long-context cache: long_read had 7671 fresh prompt tokens. The follow-up had only 22 fresh tokens and restored 7708 tokens (low) or 7734 tokens (high/budget) with fallback=false and wall 0.66-1.50 s. Short unrelated tasks mostly reported fallback=true (no snapshot before the matched prefix).
- Earlier synthetic suite result (Budget128 failed one of six) remains valid as evidence that overly tight caps can hurt; Budget256/512 passed this repository suite but should still be validated on Harbor/real project work.

### Updated recommendation

- Harness .29.5 default: reasoning_effort=low; use high selectively for difficult tasks. Keep effort stable per session and replay historical reasoning for cache.
- reasoning_budget 256 or 512 is now supported by this repository evidence as an opt-in cap when choosing High; do not use 128 as a default. Keep budget opt-in until broader project work is tested.
- RC4 release configuration remains: RC4 Long 192k Q8, IQ_RC4_DIAG=1, M5N_CACHE_META=1, host exchange, lookup 3, snapshots 2, chunk 512, 125 W, 70/73 C guard; engine default effort high for compatibility, Harness selects low.

Window note: benchmark completed 40/40 correct and wrote repo-bench-results.json. A line-ending mistake in the patched restore script caused the automatic restore step to fail; the script was converted to LF and RC3 was restored manually and verified (196608, native_vision, 125 W, NRestarts=0). Future restore waits for VRAM release before checking memory.

## Multi-step Harbor agent benchmark (23 December 2026)

Actual Harbor repository files were copied into isolated sandboxes (BALANCE.md, README.md, AGENTS.md, tools/harbor_views.py). Each agent run used a real tool loop: list_files, read_file, write_file, run_tests, with at most 7 model turns. Two tasks:

- harbor_views: read and edit tools/harbor_views.py to add camera lighthouse with position (10,20,30), target (40,50,60), preserving existing cameras; run tests and reply DONE.
- harbor_summary: read BALANCE.md and README.md, write build/harbor-summary.json with wave_counts [4,7,10], node_tests 73, python_tests 6, depot_map_id depot06_shift; run tests and reply DONE.

Setup: integrated branch server and m5n-rc4branch, temperature 0.2, top_p 0.95, max_tokens 3072 per turn, seeds 71 and 117, arms low/high/budget256/budget512, 16 runs total. Correctness required independently passing tests, all required tool steps in the trace (list/read/write/run_tests), and a clean DONE finish.

| Arm | Correct | Total wall s | Turns | Completion | Reasoning | Answer | Tool | Control | Forced transitions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low | 4/4 | 40.97 | 20 | 1322 | 230 | 8 | 1048 | 36 | 0 |
| high | 4/4 | 47.43 | 20 | 1647 | 552 | 8 | 1048 | 39 | 0 |
| budget256 | 2/4 | 87.13 | 24 | 3906 | 1634 | 4 | 2229 | 39 | 2 |
| budget512 | 4/4 | 47.77 | 20 | 1647 | 552 | 8 | 1048 | 39 | 0 |

Results:
- Low, High and budget512 completed both tasks at both seeds (4/4 each). Low was fastest and used 19.7 % fewer completion tokens than High, mostly by using 230 vs 552 reasoning tokens.
- budget512 never reached its limit on these tasks (forced=0); it behaved like High in this small suite.
- budget256 failed both harbor_views runs (2/4 overall): in both seeds it looped rewriting the file for the full 7-turn cap, made one forced reasoning transition, never called run_tests and never sent the final DONE. The final file happened to pass the independent test, but the multi-step trace and clean finish were incomplete. harbor_summary passed in both seeds. This is a real multi-step agent failure correlated with the tighter cap; causality is not isolated by a larger sample.
- Tool tokens dominated agent completion (1048 of 1322 low completion tokens; 79 %), because each write_file call carries the edited file. Reasoning reduction alone therefore has limited effect on agent wall time; tool-call shaping and number of turns matter.
- Cache: each subsequent model turn after a tool result reused the prior prefix (restored sum 19731 tokens over 20 low turns, 20640 over 20 high turns, 20640 over 20 budget512 turns, 28672 over 24 budget256 turns). Full fallback occurred only on the first/early turns (3/20 low, 4/20 high, 4/20 budget512, 4/24 budget256), confirming that reasoning replay plus tool results keeps multi-turn prefixes cache-friendly.

### Recommendation after Harbor agent benchmark

- Harness .29.5 default remains Low for multi-step agent work; High is safe and gave 4/4 as well, but was slower on this suite. Keep effort stable per session and replay reasoning/tool history for cache.
- Do not use reasoning_budget 256 as a default for agent loops: it caused incomplete loops and repeated file rewrites on both seeds. Budget 512 passed but provided no benefit over plain High on these tasks; keep budgets opt-in for future harder tasks and validate per task class.
- RC4 release configuration remains RC4 Long 192k Q8 with IQ_RC4_DIAG=1, M5N_CACHE_META=1, host exchange, lookup 3, snapshots 2, chunk 512, 125 W, 70/73 C guard; Harness requests Low explicitly.

Artifacts: gpu/agent-bench-results.json, gpu/agent-window.log. Window restored RC3 and verified props 196608, native_vision, 125 W, NRestarts=0.

