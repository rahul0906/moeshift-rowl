# Inkling 2 Mini measured results

Local measurements for the plan in
[inkling-2-mini-performance-plan.md](inkling-2-mini-performance-plan.md). They
describe one **M3 Pro MacBook Pro with 18 GB of unified memory**, macOS 27.2, a
Release Metal build of `4f8891e` plus the local experiment changes. The machine
was plugged in, with the usual desktop applications open. Numbers are
warm-cache measurements: prepared expert files and the GGUFs were already read
by macOS, so they show runtime behavior rather than cold SSD throughput.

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

## What was not measured

- A cold-storage (non-warm) 64 Ki prefill and the SSD read throughput it needs.
- Sustained normal-use runs longer than one request, and battery operation.
- Retrieval quality at 64 Ki: the context ladder ran with retrieval disabled
  for this pass.
- Prompt-cache reuse: Inkling's hybrid recurrent state makes the server force a
  full prompt re-processing (`cache_n = 0`), so the cached and fresh conversation
  turns cost the same. The conversation suite records this rather than treating
  the two as a speed comparison.
- Qwen4Exp and Qwen3.6 regression runs for the shared Metal/KV changes; only
  the focused native checks and the Inkling real-model runs were executed here.
- KV growth events: with the Q8_0 value cache layout this build allocates the
  cache eagerly, so the growth-boundary case observed no resize.
- A single-token vector-kernel relative-bias fusion. Decode stayed near
  4.7–4.8 tok/s at 8 Ki, so this pass did not show attention-dispatch dominance;
  the compact positions still avoid the host matrix and the dense bias fallback
  remains for one-token decode.
- A smaller KV growth step or a scheduler-policy change. Neither had a measured
  first failure to justify it. `LLAMA_MOE_IO_THREADS` is exposed and validated
  so the reader-thread sweep can be run without a rebuild, but a cold-cache
  sweep was not completed.
