# Instrumentation and experiment procedure

This page describes the measurement hooks used to tune SSD expert streaming on
Apple Silicon. It does not change inference behaviour; every switch below is
off or diagnostic by default. All tuning is configured in the JSON
configuration (see the [configuration reference](../../configs/README.md)); the
router filters inherited `LLAMA_*`/`GGML_*`/`LES_*`/`MB_*` variables.

## Per-request summary

Set `LLAMA_MOE_SUMMARY=1` in the model's `env` object. At the end of every
request the worker writes one stderr line:

```text
[moeshift] moe-summary: prompt_tokens=... decode_tokens=...
prompt_miss=... prompt_bytes=... prompt_hit=...
decode_miss=... decode_bytes=... decode_hit=...
verify_rows=... verify_miss=... verify_bytes=... verify_hit=...
verify_max_union=... phase_switches=...
prefetch_read=... prefetch_bytes=... prefetch_published=... prefetch_hit=... prefetch_skip=...
pmgmt_ms=... pread_p50_us=... pread_max_us=... par=...
cache_bytes=... footprint_bytes=...
```

| Field | Meaning |
|---|---|
| `prompt_tokens`, `decode_tokens` | Tokens in the request, as counted by the server (`n_prompt_tokens`, `n_decoded`). |
| `prompt_miss`, `decode_miss` | Expert installations that required a read in each phase. |
| `prompt_bytes`, `decode_bytes` | Bytes attributed to those installations, including a staged full-layer prefill read. |
| `prompt_hit`, `decode_hit` | Expert matvecs served by a resident slot. |
| `verify_rows`, `verify_miss`, `verify_bytes`, `verify_hit` | Target rows and expert traffic from speculative verification, including rejected proposals. Counters apply to both verification banks. |
| `verify_max_union`, `phase_switches` | Largest distinct expert set requested at a layer visit during verification, and the number of adaptive bank transitions. |
| `prefetch_read`, `prefetch_published`, `prefetch_hit`, `prefetch_skip` | Prefetch reads issued, published into a window, used by the main path, and arms dropped because the previous job was still running. |
| `prefetch_bytes` | Lookahead bytes read into the window or staging bank. |
| `pmgmt_ms` | Time spent inside the `map_custom` expert-management callback, summed over layers. |
| `pread_p50_us`, `pread_max_us` | Median and maximum single `preadv` duration observed during the request. |
| `par` | Achieved read parallelism: summed demand read time divided by demand wall time. Compare it with `LLAMA_MOE_IO_THREADS`. |
| `cache_bytes` | Experts resident in the prefill bank plus all decode windows, at startup. |
| `footprint_bytes` | Peak physical footprint of the worker process sampled after each decode. |

The summary line is independent of `LLAMA_MOE_QUIET`: it is emitted whenever
`LLAMA_MOE_SUMMARY=1`, even when the verbose diagnostics are suppressed.

The server also logs `[spec-summary]` with proposal attempts, missing matches,
drafts, accepted prefixes by position, target rows per bank and replay rows.
Checkpoint sizes and times include the serial reference and the target state
captured before each verification pass. Replay time covers the serial forward
passes after a restore. The `stability-margin` fallback records requests that
resume serial decoding from their reference checkpoint. Use end-to-end wall
time and emitted token counts to compare profiles.

## Per-step diagnostics

`LLAMA_MOE_QUIET=0` enables the verbose lines. Add
`LLAMA_MOE_LOG_EVERY_STEP=1` to print one line per decode step instead of the
throttled sample. The `flush_ubatch` line carries:

| Field | Meaning |
|---|---|
| `unique/l`, `miss`, `hit` | Expert matvecs per layer, expert installations, and resident hits. |
| `bytes`, `readall`, `realio` | Bytes attributed to the step, all bytes read (including prefetch), and the achieved inclusive rate. |
| `pread_wall`, `pread_sum`, `par` | Read wall time per layer, summed read time, and their ratio. |
| `pmgmt` | Expert-management callback time for the step. |
| `pfskip`, `pfwait`, `pfread`, `pfpub`, `pfhit`, `pfcached`, `usedpf` | Prefetch arms skipped, waits, reads, publications, main-path hits, predictions already cached, and experts consumed from prefetch. |
| `runs`, `avg_run`, `max_run`, `zerocopy` | Mergeable contiguous runs in the miss set and the share covered without a scatter copy. |

The `merge-scan` and `miss/layer` lines give process-wide mergeability and the
per-layer miss distribution. Both are diagnostic only.

## Isolating the gap

Three settings separate I/O from structure without changing the graph:

| Setting | Behaviour | What it isolates |
|---|---|---|
| default | `preadv` into the Metal-visible slot | total step time |
| `LLAMA_MOE_DUMMY_READ=1` | same I/O into a scratch buffer | cost of writing GPU-visible memory |
| `LLAMA_MOE_SKIP_READ=1` | no I/O, bookkeeping intact | structural floor (host work and per-layer handoff) |

Use the same prompt and token count for all three. The difference
`step(default) - step(skip)` is the exposed I/O cost; `step(skip)` is the floor
that any restructuring must beat. Output is invalid in the dummy/skip modes;
only timing is meaningful.

## Physical storage traffic

Application-level bytes are not physical bytes. Measure the drive separately:

```sh
iostat -d disk0 1 30 > /tmp/iostat.txt &
# run one fixed prompt/decode case in another terminal
```

`physical_MB / token` compared with `decode_bytes` in the summary gives the
page-cache share, and the `MB/s` column gives the drive's contribution. On the
reference M3 Pro, 2.85 MB random `pread` with `F_NOCACHE=1` at queue depth 4
measured about 11 GB/s from the application while `iostat` showed about
1.0 GB/s sustained, so the application-level figure was mostly served from the
unified buffer cache. Treat `F_NOCACHE` as advisory and verify the physical
number before sizing the read path from application counters.

## Routing trace, windows and prewarm

`LLAMA_MOE_SWEEP=<path>` writes one line per layer per decode step:

```text
L0 E:3,7,11 P:4,8,12
```

`E:` is the set the Router actually used, `P:` is the next-layer prediction.
Prefill seeds are written as `P<layer> E:...` (the last prompt token).

Two derived configurations come from that trace:

```sh
# per-layer decode window widths for a fixed total slot budget
python3 scripts/les/plan_expert_cache.py windows --trace route.txt \
  --experts-dir /path/to/experts --budget 640

# static prewarm table, read before a prompt when the decode windows are cold
python3 scripts/les/plan_expert_cache.py prewarm --trace route.txt \
  --per-layer 24 > prewarm.txt
```

For pooled architectures (Inkling 2 Mini folds 48 visits onto 24 physical
blocks), `manifest.json` describes the physical layers. Visit indices that have
no manifest entry fall back to a byte weight of 1.0, so treat the byte reduction
as relative rather than absolute. The emitted layer keys still match the visit
indices the runtime uses.

Put the results in `env.LLAMA_MOE_LAYER_WINDOWS` and `env.LLAMA_MOE_PREWARM`.
The trace is a diagnostic artefact: leave `LLAMA_MOE_SWEEP` unset for normal
runs.

## Experiment discipline

Before a run, record and stabilise the environment:

```sh
pmset -g batt                 # expect AC Power; Low Power Mode off
sysctl vm.swapusage           # record swap before/after
tmutil addexclusion /path/to/models
touch /path/to/models/.metadata_never_index
pgrep -l 'mds|mdworker|backupd'  # should be idle during the run
```

- AC power, Low Power Mode off, no other inference client, no indexing of the
  models directory, screen on.
- One change per configuration; `temperature 0`, fixed prompt, a unique prompt
  prefix so the prompt cache cannot serve it.
- Interleave control-candidate-control and use the median of at least six
  samples of 64–128 decode tokens. Treat differences below about 3% as noise.
- Record power source, memory pressure, swap delta and peak footprint with each
  run. The summary line provides the last of these.
- A faster configuration still has to pass the gates in the
  [optimisation plan](optimisation-plan-m3-pro.md#9-gates-every-configuration-must-pass):
  builds and tests, needle at 50% and 100% context, greedy output equivalence,
  tool call and reasoning round trip, footprint/swap/pressure limits, and a soak.

The [theory and measurements](THEORY.md) page keeps the machine numbers and the
published baseline used to judge a change.
