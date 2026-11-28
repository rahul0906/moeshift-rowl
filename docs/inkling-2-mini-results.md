# Inkling 2 Mini measured results

Local measurements for the plan in
[inkling-2-mini-performance-plan.md](inkling-2-mini-performance-plan.md). They
describe one **M3 Pro MacBook Pro with 18 GB of unified memory**, macOS 27.2, a
Release Metal build of `4f8891e` plus the local experiment changes. The machine
was plugged in, with the usual desktop applications open. Numbers are
warm-cache measurements: prepared expert files and the GGUFs were already read
by macOS, so they show runtime behavior rather than cold SSD throughput.

The follow-up fusion, KV-growth, retrieval, and prompt-cache measurements use the
current tree: `a281f2b` plus the changes described in this pass.

Both GGUFs stayed byte-for-byte unchanged. The Unsloth expert pack was prepared
with `tools/moe/experts.py` and passed full `verify`; the AtomicChat model was
loaded directly from GGUF.

## Commands

The reusable harness is described in [benchmarks/README.md](../benchmarks/README.md).
The runs below used local profiles outside the repository (absolute model paths
belong there, not in committed configuration).

```sh
# Screening and finalist runs with the Unsloth streaming preset.
python3 benchmarks/run.py --suite performance --binary ./build/bin/moeshift \
    --profile inkling-profile.json --port 8096 --output-dir /tmp/moeshift-experiments
python3 benchmarks/run.py --suite context --binary ./build/bin/moeshift \
    --profile inkling-profile.json --port 8096 --output-dir /tmp/moeshift-experiments

# Optional compact-vs-dense parity run (the switch is diagnostic only).
python3 benchmarks/run.py --suite performance --binary ./build/bin/moeshift \
    --profile inkling-compact.json --output-dir /tmp/moeshift-experiments
python3 benchmarks/run.py --suite performance --binary ./build/bin/moeshift \
    --profile inkling-dense.json --output-dir /tmp/moeshift-experiments
python3 benchmarks/run.py --compare compact-report.json dense-report.json

# Token IDs for exact-length fixtures come from the loaded vocabulary.
curl -s http://127.0.0.1:8080/tokenize -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","content":"fixture text"}' > fixture.tokens.json

# Fusion A/B: two performance cases at the same occupancy, one with
# variant.env.LLAMA_MOE_REL_POS_DENSE=0 and one with =1.
python3 benchmarks/run.py --suite performance --binary ./build/bin/moeshift \
    --profile fusion-profile.json --port 8096 --output-dir /tmp/fusion-experiments

# Focused parity and growth checks.
cmake --build build --target test-kv-grow test-metal-rel-bias -j 8
ctest --test-dir build -R 'test-kv-grow|test-metal-rel-bias' --output-on-failure
```

## Unsloth UD-Q4_K_XL, streaming preset

The configuration is [configs/inkling-2-mini.json](../configs/inkling-2-mini.json)
with absolute model and expert paths. Each performance row is the median of
measured runs after a warmup; the context rows used a saved token array so the
processed count is exact.

| Prompt tokens | Generated | Prefill tok/s | Decode tok/s | Time to first content |
|---:|---:|---:|---:|---:|
| 298 | 128 | 49.0* | 4.95 | 5.6 s |
| 9,528 | 128 | 150.7 | 4.80 | 63.2 s |
| 65,536 | 32 | 125.7 | 3.63 | not streamed |
| 57,621 (manual) | 16 | 130.9 | 3.49 | not streamed |

\* Short-prompt prefill includes the first-request expert-bank fill, so it is
not comparable to the long-prompt figures.

The 64 Ki run completed with a 32-token reply. Peak worker physical footprint
was 9.97 GB, system memory pressure briefly reached the warning level, and swap
did not grow during the request. The 8 Ki context case reached 8.16 GB and
normal pressure. At 64 Ki the runtime read 585 GB of expert data through the prefill
staging path — that figure is **runtime read traffic**, served mostly from the
macOS file cache, not physical SSD traffic.

## Inkling DFlash2 smoke comparison

One-run comparisons used the same 256-token prompt for target-only and DFlash2,
with the Unsloth UD-Q4_K_XL Inkling target, SSD experts, and a BF16 DFlash2 draft
on the 18 GB M3 Pro. Both arms used `prefill-max-tokens=256`; a value of 3072
caused a Metal out-of-memory failure with DFlash2 enabled. Drafting used
`n-max=7`. Memory pressure stayed normal.

| Generated | Path | Prefill tok/s | Decode tok/s | Wall time | Peak worker footprint | Draft acceptance |
|---:|---|---:|---:|---:|---:|---:|
| 16 | Target only | 54.74 | 5.03 | 7.86 s | 7.53 GB | — |
| 16 | DFlash2 | 37.32 | 4.99 | 10.07 s | 6.08 GB | 13/13 (100%) |
| 128 | Target only | 55.38 | 6.67 | 23.81 s | 7.86 GB | — |
| 128 | DFlash2 | 36.76 | 5.10 | 32.09 s | 6.14 GB | 111/111 (100%) |

These are smoke measurements, not a statistically conclusive benchmark: each
arm ran once. DFlash2 reduced measured peak footprint and had high draft
acceptance, but decode throughput and total wall time were worse in both pairs.
They show no measured speedup and do not support enabling DFlash2 by default.
Use the same `prefill-max-tokens` value in both arms of future comparisons.

### Why speculation does not pay off in this profile

The loss is in the target's expert streaming, not in the draft. Decode keeps a
per-layer expert window that is sized at model load (`llama_model::moe_decode_window()`)
and used only when a forward pass carries a single row
(`window_max_rows = 1` in `src/llama-moe-slot.cpp`). The same bound decides
`moe_decode_phase` for the graph (`src/llama-context.cpp`), so a verification
batch of `n-max + 1` rows builds the prefill expert tensors instead of the
per-layer decode views, clears the per-layer expert mapping on every forward, and
drops the window-only lookahead prefetch. Every step therefore reads the union of
the experts of all drafted positions from the SSD without reuse between steps.
That union grows with the draft length and exceeds the window (a few slots above
`n_expert_used` per layer) after one or two extra rows, and a window wide enough
for `n-max + 1` rows would need several times the expert memory this profile
exists to avoid.

The measured cost matches: in the 128-token pair, 111 accepted drafts over 16
steps means about 7.9 tokens per target step, and the DFlash2 arm's decode time
corresponds to roughly ten times the cost of a single-token step — about 1.3
times the cost per token, before the extra draft work. On top of that, with a
draft attached every prefill ubatch also runs the draft encoder and its KV
injection (`process()` in `common/speculative.cpp`), which is where the prefill
loss comes from. The runtime's `[fw]` diagnostics (`LLAMA_MOE_QUIET=1`) print
rows, expert union and read MiB per forward, which is the direct way to confirm
the union growth on another machine.

### Observations

- Decode is stable around 4.8–5.0 tok/s from a few hundred to 8 Ki tokens, then
  drops to about 3.5–3.6 tok/s at 64 Ki. That is above 75% of the 8 Ki speed
  (3.6 tok/s) at the measured depths.
- Prefill is the dominant first-token cost: tens of seconds at 8 Ki and roughly
  8–9 minutes at 64 Ki. A 64 Ki context is usable for long-prompt work but not
  interactive prefill.
- Decode reads about 0.3–0.4 GB of expert data per generated token while the
  decode cache is warming; steady-state diagnostics show roughly 140–160 MiB per
  token. Runtime read bytes are not physical SSD bytes.
- The prepared pack and the expert manifest fit comfortably; the earlier
  disk-space estimate was pessimistic once macOS reclaimed purgeable space.

## AtomicChat AD-IQ1_S, direct GGUF load

Loaded with the ordinary GGUF path, a 4,096-token context, 20 prompt tokens and
16 generated tokens:

| Prompt tokens | Generated | Prefill tok/s | Decode tok/s |
|---:|---:|---:|---:|
| 20 | 16 | 26.0 | 20.42 |

This is a useful quick smoke model and a separate low-memory option. It has not
been through the long-context ladder. Its routed quantizations differ from
Unsloth's, so its speed does not transfer. A 32-token fixed-seed completion was
also run with the dense and compact relative-position paths: the generated text
was identical.

## Relative-position memory change

Inkling previously built a host `int32` matrix of `[n_kv, n_tokens]` relative
distances for every graph. At a 3,072-token prefill batch and 65,536 KV
positions that is about 805 MiB (about 1.5 GiB at 128 Ki). The compact path now
passes one query position per token and one position per KV cell; the tiled
Metal kernel derives and clips the distance while looking up the projected bias
table. The dense matrix is still built for the fallback and for
`LLAMA_MOE_REL_POS_DENSE=1`, which exists for parity checks.

Parity was checked with fixed-seed, temperature-0 prompts: identical generated
content on the compact and dense paths. The 64 Ki context run above used the
compact path.

A paired 8,192-token A/B run (same profile, three repetitions, compact first)
measured:

| Path | Prefill tok/s | Decode tok/s | Peak footprint |
|---|---:|---:|---:|
| Compact positions | 159.8 | 4.81 | 9.90 GB |
| Dense host matrix | 159.2 | 4.69 | 10.17 GB |
| Difference | +0.4% | within run-to-run variation | about -270 MB |

The decode difference is smaller than the spread between individual runs, so it
is not a throughput win. The consistent effect is lower peak footprint; at a
64 Ki context the removed matrix is roughly 805 MB. The change is retained for
that memory headroom, with the dense path available for parity and fallback.

## Single-token relative-bias fusion

The tiled relative-bias Metal path started at 20 query tokens; shorter batches
and single-token decode went through the dense fallback. The vector kernel now
reads the same compact query/KV-cell positions and folds the projected bias into
its per-key mask. Padded and mask-excluded cells stay at `-MAXHALF`, so the
existing `-INF` block skip is unchanged. `LLAMA_MOE_REL_POS_DENSE=1` remains the
dense fallback for parity and non-Metal execution.

Paired 8,192-token A/B on an idle machine (same profile, three repetitions per
arm, 128 generated tokens):

| Path | Prefill tok/s | Decode tok/s | Peak footprint |
|---|---:|---:|---:|
| Compact fusion | 198.4 | 6.51 (6.43-6.52) | 9.86 GB |
| Dense fallback | 198.6 | 6.39 (6.26-6.67) | 10.17 GB |
| Difference | -0.1% | +1.8% | -0.31 GB |

The ~2% decode difference does not clear the 5% promotion gate, consistent with
the earlier observation that attention dispatch is not the 8 Ki bottleneck. The
fusion is retained for the removed dense allocation and for the cleaner decode
graph, not as a throughput win. An earlier A/B taken while a 9.4 GB model
download was running showed a larger apparent difference; both arms were slower
and it is not used here.

Fixed-seed completions produced byte-identical text on both paths at 7, 19, 20,
64 and 8,192 prompt tokens, covering the vector/tiled boundary and long
full-plus-sliding-window attention. `tests/test-metal-rel-bias` compares the
compact and dense masks numerically on Metal for 1, 3, 19 and 20 queries; all
four cases report exact (`max_abs=0`) parity. The dense path is retained for
parity checks.

## KV growth, scheduling and prompt cache

`LLAMA_KV_GROW_STEP` supports a linear growth step in place of the default
doubling; `tests/test-kv-grow` covers 2048 -> 2560 -> 4352 cells with a
512-cell step, including a non-power-of-two 768-cell step, and rejects growth
past the context limit. At 8 Ki, the default cache grew three times in 0.18 s and
a 2,048-cell step four times in 0.4 s; peak footprint stayed at 6.35 GB in both,
so the step has no measurable benefit at that depth and remains opt-in. The
64 Ki retrieval run below recorded six growth events in 0.9 s through the request
summary. The per-resize `KV grow`
lines are logged below the worker's normal verbosity, so the benchmark now also
reads the summary count.

`LLAMA_MOE_SCHEDULER_POLICY=demand-first` is an opt-in expert-I/O policy: a
lookahead prefetch job yields while demand reads are in flight. The default
`balanced` policy is unchanged; the new counter appears in the prefetch report.
`LLAMA_MOE_IO_THREADS` remains the reader-thread control.

Prompt-cache reuse at 3,327 and 3,339 tokens was measured on one slot with one
checkpoint: `cache_n=0` on both the cached continuation and the fresh evaluation.
The cached turn took 26.9 s and the fresh turn 24.8 s, so they are equal-cost
controls rather than a cache comparison. The server diagnostics show why: the
only checkpoint is created at the prompt end (position 3322), while reuse needs a
checkpoint older than the sliding-window horizon (the check is against 2302), so
the slot is reset. Short conversation prompts have no checkpoint at all because
the whole prompt fits one prefill batch. The conversation suite continues to
record this explicitly.

## 64 Ki retrieval and storage state

A 51,137-token prose prompt with three reference codes near 5%, 50% and 95% was
sent with retrieval enabled:

| Condition | Prefill tok/s | Prefill | Decode tok/s | Codes found |
|---|---:|---:|---:|---:|
| Warm page cache | 135.2 | 378 s | 6.24 | 2/3 in 48 tokens* |
| `LLAMA_MOE_F_NOCACHE=1` | 135.3 | 378 s | 4.99 | 3/3 in 64 tokens |

\* The third code was cut off by the 48-token output limit after the model echoed
all three reference lines; the 64-token run of the same prompt returned all three
exactly.

The two prefill rates are indistinguishable, and the worker reported the same
446 GB of demand prefill reads in both. Read accounting now reports actual file
bytes; loop-cache copies and lookahead reads are separate fields. `F_NOCACHE`
stops new pages from being cached but
does not evict pages that are already resident, and this environment does not
allow the privileged `purge` that would. The 64 Ki figure therefore remains a
warm-page-cache result; true cold-storage prefill was not measured. The lower
decode rate in the `F_NOCACHE=1` arm is consistent with uncached expert reads but
was not isolated.

## Real-model Qwen regressions

No Qwen model was run in this pass; the follow-up instruction limited work to the
already downloaded Inkling models. The smallest published Qwen3.8-Flash-Next
(`qwen4exp`) quant is 66.4 GB, above both the free disk and the 18 GB unified
memory of this machine, so that regression could not have been run here anyway.
The shared Metal/KV changes retain the focused native checks and the Inkling
real-model runs; the fusion path itself is Inkling-specific.

## What was still not measured

- A genuinely cold-storage 64 Ki prefill; see above for why `F_NOCACHE` is not
  sufficient without a privileged page-cache purge.
- Sustained normal-use runs longer than one request, and battery operation.
- A cold-cache reader-thread sweep (`LLAMA_MOE_IO_THREADS` 2/4/6/8).
- A Qwen3.6 real-model regression; only the focused native checks and the
  Inkling real-model runs were executed for the shared paths.
