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

## Remaining work

- Run Low/High/reasoning-budget quality and latency benchmarks on real agent/coding/tool tasks with fixed seeds and adequate output budgets; do not claim general quality from the synthetic fixtures.
- Decide the recommended RC4 profile/budget and finish release documentation; production switch is separate and not performed.
