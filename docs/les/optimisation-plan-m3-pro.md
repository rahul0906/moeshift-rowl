# MoE inference on an 18 GB M3 Pro: optimisation plan

Working document. It proposes measurement infrastructure, ranked experiments and code
changes for running SSD-streamed MoE models on a MacBook Pro with an M3 Pro and 18 GB
of unified memory. The implementation status below says which items are in the tree;
the throughput numbers are not claims of improvement. The plan states what to change,
how to measure it, and what the arithmetic predicts before the measurement exists.

Scope follows [AGENTS.md](../../AGENTS.md): single-user inference, opt-in prompt lookup
for SSD-streamed Inkling greedy text generation, no alternate application modes,
tuning expressed in the JSON configuration, no new dependencies, and small changes
that reuse existing components.

## Implementation status

The measurement hooks and the low-risk code changes in this plan are in the
tree; the research items are not. No throughput claim below has been re-measured
on this branch.

| Plan item | Status |
|---|---|
| §3.1 gap identity, §3.2 diag modes | Hooks were already present; the field list is documented in [instrumentation](instrumentation.md). |
| §3.3 per-request summary | Implemented as `LLAMA_MOE_SUMMARY=1` (`moe-summary` line). |
| §3.4 physical storage traffic | Measured once on the reference M3 Pro; see [THEORY.md](THEORY.md). The page-cache share is large and `F_NOCACHE` did not remove it in that test. |
| §5.6 router validation | Relaxed to window ≥ 1, prefetch depth ≥ 1, protected + recent ≤ capacity. Planner script: [plan_expert_cache.py](../../scripts/les/plan_expert_cache.py). |
| §6.1 one read wave per layer | Demand and next-layer predictions are claimed and read in one wave; the ticket covers the demand part. |
| §6.2 contiguous read merge | Enabled for every LES architecture in decode and prefill; scatter fallback retained. |
| §6.3 persistent I/O workers | One long-lived reader per layer with a one-slot mailbox. |
| §6.4 scratch buffers | Per-layer scratch reused across calls. |
| §6.5 park and prewarm in the server | Parked after each response, prewarmed before a cold prompt, generator script included. |
| §6.6 allowlist and summary | `LLAMA_MOE_IO_THREADS`, `F_NOCACHE`, `PREFETCH_UNIFIED`, `LAYER_WINDOWS`, `PREWARM`, `SUMMARY`, `SWEEP`, `HALF_LIFE` are configuration entries. |
| §5.2–§5.8 sweeps | Not run on this branch. The configuration knobs and the summary hook are ready for them. |
| §7.1 depth-one pipeline / GPU slot mapping | Not implemented: both are research items that need the §3 measurements first. |
| §7.2 cross-token prefetch | Not implemented; requires the per-layer reuse-distance trace described in §7.2. |
| §7.3 half-life | Now an option (`LLAMA_MOE_HALF_LIFE`), default unchanged at 32. Admission and per-layer retention remain as described. |

The gates in §9 are the acceptance criteria for any configuration produced with
these tools. The unit, router and planner checks pass on this branch; the
real-model gates require the models and were not run as part of the code change.

## 0. Summary

Decode on this class of machine is not GPU bound. It is bound by the bytes of expert
weights that must be fetched per generated token, and by how well the runtime overlaps
those fetches with compute:

```
tok/s  ≈  effective_read_bandwidth  /  expert_bytes_per_token
```

Everything in this plan either lowers `expert_bytes_per_token` (better cache, better
placement of RAM, lower-bit quantisation) or raises `effective_read_bandwidth` (deeper
I/O queues, merged reads, fewer round trips, less contention). The GPU has roughly
10-20× headroom at the measured token rates; the storage path does not.

Ranked by value per hour of work:

| # | Change | Kind | Predicted effect |
|---|---|---|---|
| 1 | Re-baseline on AC power, quiet host, indexing off; re-run the shipped diagnostics | none (config/procedure) | removes 10-20% measurement error, may itself gain 5-15% |
| 2 | Reclaim the existing RAM budget: sweep decode window, protected slots, per-layer widths under an 18 GB cap | config + small tool | 10-40% fewer miss bytes at constant RAM |
| 3 | Batch demand + lookahead reads into one wave; merge contiguous experts; persistent I/O workers | small code | raises effective bandwidth, cuts per-layer exposed latency |
| 4 | Fix the read path's contention (I/O thread count, `F_NOCACHE`, Spotlight/Time Machine on the experts directory) | config | storage-dependent, 0-50% |
| 5 | Model/quantisation choice driven by `bytes_per_expert` (this machine cannot use the 125B preset: disk) | none | up to 2-2.5× fewer bytes per miss |
| 6 | Wire the existing park/prewarm APIs into the server; generate a prewarm table | small code | first-token TTFT per turn, and lower idle footprint |
| 7 | One-layer-deep asynchronous pipeline (remove the per-layer GPU→CPU→GPU handoff) | large code | removes the structural floor, the largest single win if I/O is serialised |
| 8 | Slot mapping on the GPU, single command buffer per decode step | research | end goal; only with the tests in §9 |

## 1. What the machine gives us

Apple publishes 153.6 GB/s for the M3 Pro (12 × 16-bit LPDDR5-6400). Apple sold the
18 GB configuration with both CPU/GPU bins (11-core CPU / 14-core GPU and 12-core /
18-core), so confirm which one this is with `system_profiler SPHardwareDataType` before
recording any absolute number. Useful copy bandwidth is typically 65-75% of the figure,
so assume 100-105 GB/s until measured. The unified memory limit for GPU allocations
(`iogpu.wired_limit_mb`) defaults to the driver's recommended working set, roughly two
thirds of RAM — about 12 GB here.

Nothing else about the machine is known from the repository, so §3 measures it.

## 2. What this Mac has already measured

`tmp/experiments/*.json` (protocol `moeshift-experiment-v1`) contains runs from this
machine: `memory.total_bytes` 19 327 352 832, `free_disk_bytes` 79 165 227 088, model
Inkling 2 Mini UD-Q4_K_XL (17.6 GB GGUF), default wizard profile.

| Quantity | Value | Where |
|---|---|---|
| Decode, short prompt, 128 output tokens | 4.69-4.85 tok/s (210-215 ms/token) | `…-q4-k-xl-20261128T211244Z` |
| Decode, 16 384-token context | 4.31 tok/s, 415.6 MB expert bytes/token | `experiment-context-…T215434Z` |
| Decode, 65 536-token context | 5.06 tok/s, 514.7 MB expert bytes/token | same |
| Prompt processing, 8 192 tokens | 159-166 tok/s (≈51 s of TTFT) | `experiment-performance-…T220620Z` |
| Prompt processing, 16 384 tokens | 125.7 tok/s | `experiment-context-…` |
| Expert bytes per generated token | 334-515 MB | `io.expert_bytes_per_generated_token` |
| Implied runtime read rate | 1.6-2.6 GB/s | derived (bytes × tok/s) |
| Peak worker physical footprint | 9.90-10.17 GB | `peak_worker_physical_footprint_bytes` |
| Memory pressure during the run | level 2 (warning) | `peak_memory_pressure_level` |
| Swap growth during one case | +0.79 GB | `comparison-…T221616Z` |
| Power source | Battery 95%, Low Power off | `environment.power` |

Three conclusions follow, and they drive the whole plan.

1. **Decode tracks expert bytes, not context and not compute.** 210 ms/token at 334 MB
   and 197 ms/token at 515 MB are the same order: the token time moves with how much
   weight data has to be fetched, and only weakly with anything else.
2. **The read path delivers 1.6-2.6 GB/s.** Whether that is the drive's limit or the
   runtime's scheduling is the first thing to establish (§3.4). Note that
   `expert_bytes_per_generated_token` counts bytes the *runtime* read; the server pins
   `LLAMA_MOE_F_NOCACHE=0` (`tools/server/server-les.cpp:157`), so part of those reads
   may be served by the unified buffer cache rather than the SSD.
3. **The machine is memory-constrained, not memory-starved.** 10 GB of footprint with
   swap in use and pressure at level 2 means the existing decode cache (12 + 24 slots
   per layer, `configs/moeshift.json`) is already close to what fits. Any plan that
   grows the cache must state what it evicts, and must watch swap.

Also note that every prior run was on battery. A laptop on battery with a long-running
decode is exactly the case where clocks and power limits move numbers by 8-20%.

## 3. Phase A: instrumentation before optimisation

No tuning decision in §5 is safe until these five measurements exist. Each takes under
an hour and they are reusable forever.

### 3.1 The gap identity

Per decode step, the runtime already prints everything needed with
`LLAMA_MOE_QUIET=0 LLAMA_MOE_LOG_EVERY_STEP=1` from `flush_ubatch`
(`src/llama-moe-slot.cpp:2080`):

- `unique/l` — expert matvecs actually performed per layer (compute demand);
- `miss` — misses per step across all layers (the I/O driver);
- `bytes` / `readall` / `realio` — bytes and the achieved rate including prefetch;
- `pread_wall`, `pread_sum`, `par` — per-layer read wall time, summed read time, and
  their ratio (parallelism actually achieved);
- `pmgmt` — the CPU `process()` callback total, the per-layer host cost;
- `pfskip`, `pfwait`, `pfread`, `pfpub`, `pfhit`, `pfcached`, `usedpf` — prefetch
  behaviour;
- `runs`, `avg_run`, `max_run`, `zerocopy` — how mergeable the miss set is.

Define, per token:

```
T_token = T_gpu + T_host + T_io_exposed
T_io_exposed  ≥  miss_bytes_per_token / effective_bandwidth
T_host        =  pmgmt + 40 × (sync + copy + thread spawn)
```

The plan's first deliverable is a table of `T_gpu`, `T_host`, `T_io_exposed` for the
baseline. Everything that follows is judged by which of the three it moves.

### 3.2 The three diag modes already in the code

`src/llama-moe-slot.cpp:1609` provides a three-state diagnostic specifically for this
question, and it must be used before writing any I/O code:

| Setting | Behaviour | Difference it isolates |
|---|---|---|
| (default) | `preadv` straight into the Metal-visible slot | — |
| `LLAMA_MOE_DUMMY_READ=1` | same I/O, into a scratch buffer | cost of writing GPU-visible memory |
| `LLAMA_MOE_SKIP_READ=1` | no I/O at all, bookkeeping intact | structural floor: sync + host work |

`step(default) − step(skip)` is what I/O actually costs on the critical path;
`step(skip)` is the floor any restructuring has to beat.

### 3.3 A per-request summary hook

The previous experiment JSONs were produced by parsing a per-request summary line that
is **not in the current tree** (`LLAMA_MOE_SUMMARY` appears only in `tmp/`). Re-add it:
one stderr line at request end with prompt tokens, decode tokens, per-phase miss counts
and bytes, hit counts, prefetch counters, `pmgmt` total, median/max `pread` latency,
achieved parallelism, peak expert-cache bytes and peak footprint. This is a small,
self-contained addition to `tools/server` next to the existing diagnostics, and it is
the hook every later experiment uses.

### 3.4 Physical storage traffic (the missing number)

`iostat -d disk0` (or `powermetrics --samplers gpu_power,disk`) before and after a
fixed 128-token generation gives physical bytes read. Then:

- `physical_MB / token` versus `expert_bytes_per_generated_token` gives the page-cache
  hit share. If the page cache is serving a large share, `F_NOCACHE` experiments (§5.4)
  and cache sizing change meaning.
- `physical_MB/s` is the drive's real contribution, which the plan needs to compute the
  ceiling for `T_io_exposed`. A modern internal NVMe sustains several GB/s at queue
  depth ≥ 4; a 1.6 GB/s figure would mean the queue is starved, not the drive.

### 3.5 Hardware microbenchmarks

One screen of numbers, kept in `THEORY.md`:

- copy bandwidth: a 4 GB `MTLBuffer` copy and a 4 GB `memcpy`, both measured, not spec;
- matvec throughput: a 2048 × 8 × 576 `mul_mat_id` shape at the real quantisation, to
  see the GPU's achievable fraction for the actual decode kernel;
- storage: random 2.85 MB `pread` at queue depths 1, 2, 4, 8, 16 with `F_NOCACHE=1`,
  and the same sequential. This single curve decides whether more I/O threads can help
  (§5.4) and what `T_io_exposed` can become.

## 4. Theory: ceilings for the three supported models

`bytes_per_slot_all_layers` (`src/llama-moe-experts.cpp:167`) summed from the manifest's
`bytes_per_expert` gives the exact per-layer expert stride. The numbers below are the
documented values from [protected decode cache](protected-decode-cache.md#capacity-and-memory);
confirm them from `manifest.json` before relying on any of them.

| Preset | Expert bytes per routed site | Routed sites | Bytes per expert read | All-miss bytes/token (top-8) | RAM per slot across layers |
|---|---:|---:|---:|---:|---:|
| Qwen 3.8 Flash Next, IQ3_XXS | 1.746 MB | 48 layers | 1.75 MB | 670 MB | 83.8 MB |
| Qwen3.6-35B-A3B, UD-Q6_K_XL | 2.847 MB | 40 layers | 2.85 MB | 911 MB | 113.9 MB |
| Inkling 2 Mini, UD-Q4_K_XL | 9.62 MB | 24 pooled blocks (48 visits) | 9.62 MB | 1 847 MB | 230.9 MB |

Inkling's rows differ because its windows are pooled: 48 visits fold onto 24 blocks, and
the second visit to a block finds the first visit's experts resident, so the per-token
cost is 24 blocks' worth of reads, not 48. The documented 230.9 MB figure is the sum
over blocks, which is 9.62 MB per block.

Ceilings at a hypothetical 4 GB/s of effective read bandwidth and a 78% hit rate:

| Preset | Miss bytes/token | Tokens/s at 2 GB/s | at 4 GB/s | Bound by memory bandwidth? |
|---|---:|---:|---:|---|
| Flash Next IQ3_XXS | 147 MB | 14 | 27 | no (670 MB memory traffic ≈ 6.5 ms) |
| Qwen3.6 Q6_K_XL | 200 MB | 10 | 20 | no (911 MB ≈ 8.8 ms) |
| Inkling Q4_K_XL | 406 MB | 5 | 10 | no (1.8 GB ≈ 17 ms) |

The measured Inkling baseline (4.8 tok/s, 334 MB/token) sits exactly where a 1.6-2 GB/s
read path predicts. That consistency is the strongest argument for the plan's ordering:
I/O bytes and I/O scheduling first, kernels last.

**Model choice on this machine.** 79 GB of free disk rules out the 125B preset (120 GB).
Between the two that fit, the decode cost is proportional to bytes per expert read, and
the same RAM buys three times as many slots at Qwen3.6 as at Inkling:

| Candidate | Disk | Bytes/miss | Slots per 4 GB of decode cache |
|---|---:|---:|---:|
| Qwen3.6-35B-A3B UD-Q6_K_XL | ≈61 GB | 2.85 MB | 35 |
| Qwen3.6-35B-A3B at a 4-4.5 bit quant, if quality holds | ≈20-24 GB | ≈1.9-2.1 MB | 55-75 |
| Inkling 2 Mini UD-Q4_K_XL (installed) | ≈34 GB | 9.62 MB | 17 |

If a lower-bit Qwen3.6 quant passes the quality gates in §9 it is worth roughly 2× on
both axes at once, for no code change. That is the cheapest large win available, and it
is a labelled quality trade that the plan treats like any other experiment.

## 5. Experiments, cheapest first

Each entry: hypothesis, change, where, predicted effect, how it is judged. One change
per config, control-candidate-control, median of ≥ 6 samples of 64-128 decode tokens,
`temperature 0`, fixed prompt, unique prompt prefix so nothing is served from the prompt
cache.

### 5.1 Procedure and environment (do this first, costs nothing)

- AC power, Low Power Mode off, nothing else running, screen on, no video, no indexing.
- Exclude the models directory from Spotlight and Time Machine
  (`touch <dir>/.metadata_never_index`, `tmutil addexclusion <dir>`); add a verification
  step that `mdworker`/`mds` and `backupd` are idle during a run.
- Confirm the experts directory is on the internal SSD and not a network or external
  volume.
- Record, per run: power source, pressure level, swap delta, peak footprint.

Predicted: 5-20% on both prefill and decode, purely from removing contention and
battery clocks. This has to be re-baselined before any other A/B, otherwise every later
delta is measured against a moving floor.

### 5.2 GPU keepalive

`LLAMA_GPU_KEEPALIVE=0` versus `1`. The keepalive burns a compute queue continuously
(`tools/server/gpu-keepalive.mm:33`) to hold clocks up during I/O gaps; the
[documentation](gpu-keepalive.md) states the effect was observed only on an M4 Pro.

Predicted 0-5%; possibly negative on a bandwidth-starved machine where it competes for
memory. Judge by decode tok/s and by `T_io_exposed`.

### 5.3 CPU thread count

`threads` 10 → 5, 6, 8. Per-layer host work is one thread; extra threads do not shorten
it and can bounce the tiny per-layer op onto E cores. Predicted 0-3%, measured on both
decode (host-bound) and prefill (GEMM is on the GPU; CPU threads serve tokenisation and
sampling).

### 5.4 Storage path

| Knob | Now | Sweep | Note |
|---|---|---|---|
| `LLAMA_MOE_IO_THREADS` | 4 (`llama-moe-slot.cpp:56`) | 1, 2, 4, 8, 16 | code comment records single-thread sequential order beating 4 for prefill; decode is the opposite question |
| `LLAMA_MOE_F_NOCACHE` | forced `0` (`server-les.cpp:157`) | `0`, `auto`, `1` | `auto` = bypass in prefill, cache in decode (`llama-moe-slot.cpp:1459`) |
| `LLAMA_MOE_PREFETCH_UNIFIED` | 1 | `1`, `0` | unified LRU is the documented default; partitioning is only an A/B control |

These three are not in the router's environment allowlist
(`tools/server/server-les-router.cpp:227`), so they must be run either by launching the
worker directly (`moeshift --worker --model … --moe-experts … --port 8081` with the
variable exported) or by adding them to the allowlist. The second option is a two-line
change and a documentation line; it is the right one if any of them wins.

Predicted: `io_threads` alone can move decode by ±20% depending on the drive's queue
behaviour; `F_NOCACHE` matters only once §3.4 shows page-cache pressure.

### 5.5 The RAM allocation problem (highest value per hour)

Constraints: 18 GB total, ~10 GB worker footprint today, pressure level 2, swap in use.
Fixed costs: resident dense weights, the shared prefill bank (`moe-prefill-bank` ×
per-layer stride per family group, `llama-moe-tensor-loader.cpp:90`), KV/context and
scratch. Everything else is the decode cache, and it is the only part that reduces miss
bytes.

Sweep, with a hard cap on peak footprint (watchdog kills the run at the cap):

| Knob | Now | Sweep |
|---|---|---|
| `LLAMA_MOE_PROTECTED_SLOTS` | 24 (Qwen) / 6 (Inkling) | 0, 8, 16, 24, 32, 48 |
| `LLAMA_MOE_DECODE_WINDOW` | 12 | 8, 12 (with protected 0; see §5.6) |
| `LLAMA_MOE_LAYER_WINDOWS` | off (uniform) | per-layer allocation from the sweep dump |
| `moe-prefill-bank` | 512 / 256 / 128 | halve it and move the RAM to decode windows |
| `ctx-size` | 65 536 | 32 768 — context buffers grow lazily (`LLAMA_KV_GROW=1`) but the cap still reserves virtual ranges |
| `cache-type-k`/`-v` | `q8_0` | `f16` as a control |

The last row is not cosmetic: quantised KV has been measured much slower on hybrid
models whose attention layers are few, and Qwen3.6 has KV in only 10 of 40 layers, so
`f16` is affordable here and might be faster. Measure, do not assume.

Predicted: 10-40% fewer miss bytes for the same total footprint. This is the experiment
most likely to produce a stable, publishable configuration win.

### 5.6 Per-layer window widths

`LLAMA_MOE_LAYER_WINDOWS` already exists (`src/llama-model.cpp:2179`) and the code
comments record that the capacity-to-miss curve differs strongly by layer ("layer 0
needs c≈200 to saturate, most layers c≈96"). The allocation is currently uniform.

Plan: dump a routing trace with `LLAMA_MOE_SWEEP=<path>` (one line per layer per step:
real experts and the prediction), then solve a small knapsack — maximise bytes saved
per MB of RAM — and emit a `LLAMA_MOE_LAYER_WINDOWS` string. This is a script plus a
config, no engine change.

Caveat to fix first: the router rejected any protected-slot configuration except window
12 / prefetch depth 3 (`server-les-router.cpp:258`), and the docs repeated that rule.
The validation is now "window ≥ 1, prefetch depth ≥ 1, protected + recent ≤ capacity";
`configs/README.md` and [protected decode cache](protected-decode-cache.md) are
updated and the engine keeps the capacity check. The 15-recent-slot assumption is derived, not physical, and
`les_protected_cache::configure()` already takes `recent` as a parameter.

### 5.7 Prefill

Prefill is what an agent feels: 8 192 tokens cost 51 s at 160 tok/s on this machine.
Sweep `prefill-max-tokens` 1024 / 2048 / 3072 / 4096 / 6144 and the prefill bank around
it, and measure both prefill tok/s and peak footprint. Larger microbatches reuse each
expert read across more rows; the Qwen path already switches to full-layer reads from
1 024 rows (`docs/les/adaptive-prefill.md`). Also confirm the prefill read pipeline
(`LLAMA_MOE_PREFILL_PIPELINE`) is staging: `pread_sum > 0` with `par < 1` in the
prefill log line means it is.

Predicted: 10-40% prefill, at a footprint cost that §5.5 then has to pay back.

### 5.8 Prompt cache in the client loop

The benchmark protocol disables prompt caching (`cache_prompt: false`), which is right
for comparability and wrong for agent workloads. For the real OpenCode/coding loop,
verify `cache_n > 0` on turn two and that `ctx-checkpoints 1` behaves. A long agent
conversation with a working prompt cache turns the second TTFT from tens of seconds into
a fraction of a second; that is worth more wall clock than any kernel change here.

## 6. Small code changes (days, low risk)

### 6.1 One read wave per layer, not two

**Now.** `process()` starts the current layer's demand reads
(`llama-moe-slot.cpp:2996`), and only after that thread finishes does it arm the
next-layer prefetch (`llama-moe-slot.cpp:701`). The two phases share one drive.

**Change.** Inside the same I/O wave: sort demand misses and predicted ids by expert,
deduplicate, merge contiguous runs, then issue both sets as one batch on
`LLAMA_MOE_IO_THREADS` threads. The layer's readiness wait covers only the demand part,
so correctness is unchanged while the queue depth seen by the drive doubles.

**Why it should help.** The design intent is already documented in `arm()`: reads that
complete during the current layer's compute are free. Serialising the second batch
behind the first throws away the end of the compute window.

**Judge by:** `par` (achieved read parallelism), `T_io_exposed`, decode tok/s, and the
`pfskip` counter (arms dropped because a job was still running — it should fall).

### 6.2 Merge contiguous expert reads for every architecture

`install_packed_wave` merges runs only for `LLM_ARCH_INKLING2_LOOP` and only in prefill
(`llama-moe-slot.cpp:1965`). The comment above `accumulate_runs` explains that expert
ids are file-contiguous by construction, and the runtime already collects the statistics
(`merge-scan: … syscalls=…% of current`) to size the win before it is coded.

**Change.** Enable the span merge in the decode path for all LES architectures; keep the
existing `kMoeSsdMaxIov` bound and the scatter fallback.

**Judge by:** `zerocopy%` and `avg_run` in the diagnostic, then tok/s at fixed
`io_threads`.

### 6.3 Persistent I/O workers

`start_demand` creates and joins a `std::thread` per layer per token
(`llama-moe-slot.cpp:666`, `:682`). At 40 layers that is 40 thread creations and 40
joins per token; at 60 ms/token that is a few percent, at 200 ms/token less. The
lookahead worker (`lookahead_expert_prefetch::worker`) already demonstrates the pattern
that should be used here: one long-lived thread per layer with a job slot.

**Change.** Replace the spawn with a per-layer persistent worker and a one-slot mailbox;
preserve the existing ordering contract (a layer owns its read job; the previous layer
is synchronised by its GPU dependency).

**Judge by:** `pmgmt`, `T_host`, tok/s at `LLAMA_MOE_SKIP_READ=1` (this is exactly the
mode that exposes structural cost).

### 6.4 Scratch buffers instead of per-layer allocations

`process()` allocates `experts`, `slots`, `requested`, `pending` and `keep` per layer per
token (`llama-moe-slot.cpp:2763`-`2864`). Move them into `layer_state`. Small, safe,
and it makes the `SKIP_READ` floor lower, which makes every later measurement cleaner.

### 6.5 Park and prewarm in the server

`llama_moe_park_expert_memory()` and `llama_moe_prewarm_experts()` exist in the public
API (`include/llama.h:997`, `:1004`) and are called from `tools/cli/cli.cpp:639`, but the
server calls neither. On 18 GB that has two costs: the decode cache stays resident
between turns, and each new conversation starts with every window cold.

**Change.** After a response completes and before the next prefill, park; before the
next prefill of a warm conversation, re-run the prewarm table if one is configured
(`LLAMA_MOE_PREWARM=<path>`, format described at `llama-moe-slot.cpp:2266`). Publish the
table with a small generator script from a sweep trace, as with §5.6.

**Judge by:** peak footprint and pressure level between turns, plus TTFT of the first
token in each turn on a fixed prompt.

### 6.6 Re-add the per-request summary (§3.3)

Also expose `LLAMA_MOE_IO_THREADS`, `LLAMA_MOE_LAYER_WINDOWS`, `LLAMA_MOE_PREWARM`,
`LLAMA_MOE_F_NOCACHE` and `LLAMA_MOE_SUMMARY` in the router's allowlist with one line
each in `configs/README.md`, so that tuning stays in the JSON configuration as
AGENTS.md requires instead of needing a shell.

## 7. Structural changes (weeks)

### 7.1 The per-layer handoff is the structural cost

Each decode layer currently ends in a host round trip: the router's top-k lands on the
GPU, a `map_custom` CPU op reads it, allocates slots, starts reads, writes slot ids back,
and the GPU resumes. The op is `llama-moe-slot.cpp:2653`; the graph is built in
`src/models/qwen35moe.cpp:226`-`237`, and the read-side wait is already encoded on the
GPU (`ggml-metal-context.m:730`), so what remains on the host is slot allocation.

Consequences: 40 host↔device synchronisations per token, and the GPU is idle while the
host chooses victims. `pmgmt` (3.5 ms/token at one row, measured by the author) is only
the measured part of that; the synchronisation and copy cost sits in the scheduler and
does not appear in `pmgmt`.

Two changes, in order:

**(a) Depth-one pipeline.** Let the host process layer *L*'s expert ids while the GPU
executes layer *L−1*'s experts. Mechanically: keep the current split but move the host
work off the scheduler's blocking path — a dedicated thread that waits on a Metal event
recorded immediately after the top-k (`ggml_metal_event_record` is already used by the
backend), allocates and launches reads for *L*, then publishes the slot ids for *L*'s
`mul_mat_id` before the GPU reaches it. The existing `les_io` ticket/wait pair
(`ggml/src/ggml-metal/bridge.h`) is the ordering primitive; this extends it rather than
replacing it.

**(b) Slot mapping on the GPU.** Add a small kernel that maps *expert id → slot* from a
device-resident table, and move cache metadata (age, group, frequency) into a
device-visible buffer. The host then only has to *observe* which experts arrived
(asynchronously) to schedule reads, and the whole decode step can be one command
buffer. This is the only design in this document that removes the handoff entirely; it
is also the one that can silently corrupt output if the host and device views of the
cache disagree, so it must land with the tests in §9 and a device-side assertion that
every published slot matches the host's mapping.

Do not start (a) or (b) before §6.1-§6.4 have landed and the `SKIP_READ` floor is known:
the floor is the number these changes have to beat.

### 7.2 Cross-token prefetch

Within a token, expert sets are temporally stable: the same layers tend to request the
same experts for consecutive tokens. The used set per layer is known at the end of each
`process()` call and is already recorded for diagnostics.

Plan: (1) quantify from the sweep dump — `P(expert used at t+1 | used at t)` per layer,
and the marginal byte saving of a k-token lookback; (2) if the arithmetic pays, use the
existing `predicted` plumbing (`llama-moe-slot.cpp:2944`) to fetch the previous token's
set for layer *L* during token *t*'s later layers, respecting the existing prefetch
budget (`LLAMA_MOE_PREFETCH_READ`) and never evicting requested entries.

This is the cheapest way to convert "40 small serial reads" into "one batched read per
token", which is what the drive actually wants.

### 7.3 Policy work that the code already anticipates

- **Half-life.** `frequency` decay is a fixed `2^(-1/32)`
  (`src/llama-moe-protected-cache.h:50`) and the docs call it "not a measured optimum".
  Make it a documented option and sweep 16 / 32 / 64 / 128.
- **Admission.** Current admission compares the recent victim's score with the weakest
  protected entry. A frequency-vs-recency blend with an explicit tie-break against
  prefetch-predicted entries is a small, testable delta; `tests/test-les-protected-cache.cpp`
  already covers the policy in isolation.
- **Layer-aware retention.** Layers are not equally predictable; the sweep dump gives the
  per-layer reuse distance to justify either a per-layer half-life or per-layer windows
  (§5.6 covers the sizing half).

### 7.4 What not to do

Recorded so the next session does not repeat them:

- **Do not fuse small kernels** to chase the gap. Under a Metal command buffer with
  concurrency enabled, fusion has repeatedly measured at zero; the time is in the big
  matvecs and in the waits.
- **Do not raise `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` without raising the read budget.**
  Arm is dropped when a job is in flight (`pfskip`), so deeper prediction mostly throws
  work away.
- **Do not turn prefetch off** to "simplify" the read path; the design notes record the
  opposite conclusion.
- **Do not grow the prefill bank** on this machine. It is a fixed shared allocation that
  competes directly with the decode cache, and decode is where the tokens are.
- **Do not trust q8_0 KV** without the A/B in §5.5; it has been measurably slower on
  hybrid models with few attention layers.
- **Do not measure on battery**, and do not compare runs from different power states.
- **Do not believe a single run.** Two consecutive runs of the same Inkling
  configuration that differed by one flag came out 2.5% apart on decode
  (`comparison-20261126T221616Z`), so treat anything under about 3% as noise and
  interleave control-candidate-control.

## 8. Sequencing and expected shape

| Phase | Work | Exit criterion |
|---|---|---|
| A (1-2 days) | §3 instrumentation, §5.1 environment, re-baseline | `THEORY.md` filled; `gap identity` table for the baseline; physical bytes/token known |
| B (3-5 days) | §5.2-§5.8 sweeps, §6.3-§6.6 small changes | best configuration under an 18 GB cap, with swap delta 0 and gates passed |
| C (1-2 weeks) | §6.1, §6.2, §7.2 | read parallelism `par` close to `io_threads`; `SKIP_READ` floor measured and the gap to it explained |
| D (2-4 weeks) | §7.1(a) | host work no longer inside the token's critical path; measured on `SKIP_READ` |
| E (research) | §7.1(b), §5.6 knapsack, §7.3 | reviewed, tested, documented |

Expected cumulative gain is stated as a range because the largest lever (Phase A/B
environment and RAM allocation) is unmeasured: plausibly 1.3-1.8× decode by the end of
Phase B, with Phase C/D worth a further 1.2-1.6× if §3.1 shows the I/O is serialised
per layer. If §3.1 instead shows the read path is already at the drive's bandwidth with
a full queue, Phases C and D shrink to "keep the queue full" and the plan's weight moves
to model/quantisation choice (§4).

## 9. Gates every configuration must pass

A configuration is not "faster" until it passes all of these, on the same build:

1. Builds and unit/behaviour tests: `test-les-active-ranges`, `test-les-protected-cache`,
   `test-metal-moe-phases`, `test-ssd-rows`, `test-kv-grow`, `test-indexer-keys`,
   `test-kv-state-compat`. Any change to a shared component also needs
   `tests/test-moeshift-inference.py` (synthetic execution across the other model
   families, as AGENTS.md requires) and `tests/test-moeshift-parent.py` if worker
   lifetime is touched.
2. A needle at ~50% and ~100% of the configured context, answered exactly.
3. Greedy output equivalence against the previous best for any change that claims to be
   neutral (same prompt, `temperature 0`, identical output hash — the experiment
   harness already records `content_sha256`).
4. A tool-call round trip and a reasoning-mode answer, on a model configuration that
   keeps the same chat template and sampling settings.
5. Peak worker footprint under the chosen cap, `swap_delta_bytes == 0`, pressure level
   ≤ 1 during the run.
6. A soak: five sequential 128-token generations plus one long-context prompt, watching
   for footprint growth and throughput decay.

## 10. Open questions

Each of these changes what the plan does next; none is answerable from the repository.

1. Is `T_io_exposed` ≈ miss_bytes / drive bandwidth (batched) or ≈ 40 × per-layer
   latency (serialised)? §3.2 answers it.
2. What is the page-cache share of the expert reads today? §3.4.
3. What fraction of the 210 ms/token is GPU compute? The `SKIP_READ` floor plus a
   `GGML_METAL_GRAPH_DEBUG` run gives a first split; Metal System Trace gives the rest.
4. Which layers deserve the decode-cache RAM? §5.6's knapsack.
5. Does a 4-4.5 bit Qwen3.6 quant pass quality gates on real coding tasks? If yes it
   is worth more than every code change in this document.
6. Is the 18 GB cap better spent on the decode cache or on the prefill bank for the
   agent loop (many 8-16K prompts, short replies)? §5.5 and §5.7 answer it jointly.

## 11. Equipment notes

- Build: `cmake --preset arm64-apple-clang-release` into `build-arm64-apple-clang-release`,
  or the existing `build/` (Release, Metal + BLAS, per the recorded CMake cache).
- The router filters inherited `LLAMA_*`/`GGML_*` variables by design
  (`server-les-router.cpp:128`-`141`), so experimental knobs need either a direct
  `--worker` launch or the allowlist change in §6.6.
- `--moe-k-decode` / `--moe-k-prefill` (`common/arg.cpp:2310`) reduce top-k and therefore
  expert bytes per token linearly. They are a quality trade, not a free lever; keep them
  out of the main line and evaluate them only if §5 exhausts the lossless options.
- Model files: the experts directory must match the exact GGUF
  (`llama-moe-experts.cpp` validates stride and size at load). Never mix preparation
  runs.
