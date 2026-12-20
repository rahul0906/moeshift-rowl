# Qwen4 profiling and cache experiments

This note records local Qwen4-35B-A3B GSQ-RCO IQ3_XXS experiments from
2026-12-18 and 2026-12-19 on an M3 Pro with 18 GB unified memory. These are
observations from one machine and a small number of sequential runs, not
benchmark claims for other Macs or workloads.

## Decode and MTP runs

The six-prompt decode comparisons used the same local model and expert files, a
4,096-token context, 1,024-token prefill cap, Q8_0 K/V cache, 12-slot decode window,
lookahead prefetch depth 3, six extra protected slots, temperature 0 and
1,000-token response cap. The six-prompt set covers Python, math, creative
writing, JSON, general knowledge and code debugging. All six responses in the
profiled comparisons reached the response cap. The initial manual coding pilot
used a 4,096-token context, 1,024-token prefill cap, 89 prompt tokens and
generated 1,000 tokens, but its sampling settings were not saved;
`build/pr27-evidence/qwen4-manual-test.json` preserves a configuration snapshot,
not that response or its timings.

| Pass | Baseline decode tok/s | MTP decode tok/s | MTP acceptance | Requests | Notes |
|---|---:|---:|---:|---:|---|
| Initial manual coding prompt | 23.8706 | 31.9846 | 623 / 747 drafted tokens (83.4%) | 1 | 89 prompt tokens, 1,000 generated tokens; single observation |
| Early six-prompt pair | 25.78 | 31.54 | Per-prompt counters saved in the run reports | 6 each | Initial sequential `off`/`on` run |
| Phase 1, profile enabled | 27.00 | 32.13 | 3,390 / 5,167 drafted tokens (65.6%) | 6 each | Both runs enabled native profiling; +18.97% observed throughput |
| Phase 1, profile disabled | 27.04 | 30.26 | 3,390 / 5,167 drafted tokens (65.6%) | 6 each | Same prompts with the profile flag disabled; +11.90% observed throughput |
| Phase 2, profile enabled | 23.78 | 29.29 | 3,390 / 5,167 drafted tokens (65.6%) | 6 each | Later paired run; +23.14% observed throughput |

The initial manual result is the 89-token prompt / 1,000-token coding request
recorded during the session. The early pair is represented
by run IDs `20261219-043401-off-73df88` and
`20261219-043854-on-ffc69f`. Phase 1 is the four runs with IDs beginning
`20261219-053052`, `20261219-053501`, `20261219-053907` and
`20261219-054315`; phase 2 is `20261219-183555-off-b3566c` and
`20261219-184022-on-47e65a` under `profiling/runs/`.

In the saved Phase 1 and Phase 2 comparisons, generated content and exposed
reasoning matched exactly between each `off` and `on` run for all six prompts.
They were all cut off at the 1,000-token limit, so this is parity for these
partial outputs, not evidence that longer completions are equivalent. Per
prompt acceptance varied substantially; the aggregate is a token-weighted
total, not a quality measure.

### Profile phase costs

These totals divide each phase's summed microseconds by the six API-reported
1,000-token responses. `target_decode` is the target forward pass that verifies
the draft rows. The runtime cycle also includes time not named in the phase
fields (about 0.006 ms per output token in these runs).

| Phase (ms per output token) | Phase 1 off | Phase 1 MTP | Phase 2 off | Phase 2 MTP |
|---|---:|---:|---:|---:|
| Draft forward pass | 0.000 | 2.092 | 0.000 | 2.063 |
| Target decode / verification | 33.357 | 25.951 | 38.164 | 28.896 |
| MTP processing | 0.000 | 2.948 | 0.000 | 3.053 |
| Sampling | 3.666 | 0.119 | 3.872 | 0.119 |
| Full profile cycle | 37.029 | 31.124 | 42.044 | 34.144 |

The MTP group mix was the same in Phase 1 and Phase 2. The profile saw 2,604
cycles and 5,167 drafted tokens, of which it accepted 3,390 (65.61%). It
accounted for 5,994 output tokens across those cycles; the six first output
tokens are outside the profiled decode cycles.

| Target rows | Accepted drafts / cycle | Cycles | Output tokens in those cycles |
|---:|---:|---:|---:|
| 1 | 0 | 13 | 13 |
| 2 | 0 | 3 | 3 |
| 2 | 1 | 12 | 24 |
| 3 | 0 | 632 | 632 |
| 3 | 1 | 510 | 1,020 |
| 3 | 2 | 1,434 | 4,302 |

Qwen4 builds a lookahead prediction only for a one-row decode. The Phase 2 MTP
run had just 13 one-row cycles, with 28 prefetch reads, 11 used and one wasted;
the 2- and 3-row verification cycles bypassed that prediction path. These
prefetch totals therefore describe a small part of the MTP workload. Multi-row
verification can also need more unique experts than the persistent cache can
hold. The runtime maps those excess rows into transient spill slots and reports
them as `overflow`; they are spill allocations, not failed requests. Phase 2
counted 431,033 such slots, or 71.84 per generated token, concentrated in the
3-row groups.

Layer 39 is a capture limit in this Phase 2 profile: across the six MTP
requests it recorded 32,950 misses and 44,537,856,000 packed loaded bytes, but
zero completed `read_bytes` and 58,122,240 resident-cache bytes. The profile
was closed at `llama_decode` return, before its outstanding asynchronous reads
completed, so those completed-read and resident-page counts understate activity
for that layer. Do not treat the zero read count as zero I/O or as physical SSD
traffic.

## Phase 3: paired Metal profile

The Phase 3 pair used the same six prompts and 1,000-token response cap, the
same 4,096-token context, 1,024-token prefill cap, Q8_0 K/V cache, 12-slot
decode window, and 28 extra protected slots. Both runs had internal profiling
enabled; only `spec-type` changed from `none` to `draft-mtp` in the effective
configuration. The comparison is in
`profiling/runs/20261219-214930-on-513870/comparison.md`.

| Metric | MTP off (`20261219-214515-off-e7cb3f`) | MTP on (`20261219-214930-on-513870`) |
|---|---:|---:|
| Aggregate decode throughput | 25.05 tok/s | 35.22 tok/s |
| Sum of decode time | 239.49 s | 170.37 s |
| Profiled cycles | 5,994 | 2,604 |
| MTP drafts accepted | — | 3,390 / 5,167 (65.6%) |
| Combined Metal segment duration | 167.14 s | 114.80 s |
| Summed intra-cycle Metal gaps | 66.43 s | 38.43 s |
| Prefetch reads / used | 286,695 / 103,116 | 18 / 4 |
| Demand cache misses | 290,711 | 481,794 |
| Per-layer install-wall / GPU-gap Pearson *r* (40 layers) | 0.992 | 0.983 |

The observed aggregate throughput difference was +40.57% for this sequential
pair. All six MTP responses generated exactly 1,000 tokens, matched the MTP-off
content and exposed reasoning byte-for-byte, and ended with `finish_reason:
length`. These are matching capped outputs, not complete answers or evidence
of parity beyond the cap. Per-prompt MTP acceptance ranged from 46.3% to 78.8%.

Both runs had 41 tagged and measured command-buffer segments per cycle, 100%
timestamp coverage and zero profiling-tag overflow. Metal segment totals sum
combined command-buffer intervals, not isolated kernel time. MTP-on cycles
usually verify multiple target rows and can commit multiple output tokens, so
per-cycle durations are not directly comparable as per-token costs. The
per-layer install-wall/GPU-gap correlation is an association only; neither
these totals nor Pearson *r* identify what caused the throughput difference.
MTP-on profiles also counted 77–131 transient overflow slots per cycle across
the prompts; these are spill slots for experts outside the persistent cache,
not failed requests. Host `router_map_elapsed_us` was 19.9–23.1 ms per output
token with MTP on, compared with 27.8–36.9 ms with MTP off, but it is a CPU
elapsed proxy rather than isolated GPU or disk time.

The saved software byte counters show a different I/O mix: MTP-on requests
reported about 11.4–20.6 MB of `read_bytes` and 86.5–107.6 MB of
`loaded_bytes` per output token, while MTP-off requests reported 15.3–45.9 MB
and 41.8–69.6 MB respectively. Reported `prefetch_bytes` fell from 48.5–64.2
MB per token with MTP off to 0–10.9 KB with MTP on, consistent with the run
totals of 286,695/103,116 prefetch reads/uses versus 18/4. These counters
describe software-accounted payload; reads may be served by the OS page cache
and are not physical SSD traffic. The pair does not establish why these
prefetch counters changed or whether extra first-row prefetch would help.

Phase 4 below tested first-row verification prefetch with MTP on, holding the
model, prompts, 28 extra protected slots, sampling, and profiling fixed while
changing only `LLAMA_MOE_QWEN4_VERIFY_PREFETCH` across 0, 1, and 2. A stronger
follow-up should repeat from fresh server instances in alternating setting
order, compare throughput with first-row/multi-row read, use/waste, overlap and
wait counters, and retain exact content/reasoning, finish, token-count and
draft-counter checks for each request.

## Phase 4: Qwen4 verification-prefetch sweep

The six-prompt Phase 4 bundle is
`profiling/prefetch-runs/20261219-224534-436cba/`. It ran settings 0, 1 and 2
sequentially, each in a fresh MTP server with 28 extra protected slots and the
six-prompt, 1,000-token response cap. The run IDs are
`20261219-224534-on-3d5808`, `20261219-224909-on-522ca9` and
`20261219-225246-on-5df2d9`. The saved effective configurations match apart
from `LLAMA_MOE_QWEN4_VERIFY_PREFETCH`. All six contents, exposed reasoning,
finish reasons, completion counts and MTP draft counters match. These are
matching capped outputs, not complete answers.

| Setting | Weighted decode tok/s | Change vs 0 | Completed multi-row reads | Multi-row used / wasted | Install wall | Combined Metal segments | Metal gaps | Cache misses |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 30.07 | — | 0 | 0 / 0 | 72.43 s | 120.18 s | 60.89 s | 481,794 |
| 1 | 29.61 | -1.53% | 1,865 | 673 / 279 | 72.46 s | 123.09 s | 60.70 s | 481,128 |
| 2 | 26.21 | -12.86% | 2,472 | 1,001 / 350 | 77.01 s | 137.18 s | 69.97 s | 480,848 |

Each run recorded 2,591 multi-row verification cycles. Qwen4 has 40 expert
layers and 39 transitions between them, so `cycles × 39` gives exactly
101,049 potential multi-row prediction opportunities per setting. Against
that denominator, settings 1 and 2 completed about 0.0185 and 0.0245 reads
per opportunity, and used about 0.00666 and 0.00991. The saved profiles
predate candidate-selection counters, so candidate, cached, uncached,
policy-rejected, no-slot, pinned-out, budget, submission and match totals are
unavailable for this six-prompt sweep; the report leaves those fields blank.

A separate one-prompt Python diagnostic used a 256-token cap and the same
three settings. It passed output, reasoning, finish, token-count and draft
parity checks. Throughput was 27.77, 27.82 and 26.61 tok/s for settings 0, 1
and 2, with 61.7% draft acceptance in each. Its 114 multi-row cycles imply
4,446 potential opportunities. Settings 1 and 2 each reported 35,568
candidates (8 per opportunity), 23,206/23,211 cached, 12,362/12,357 uncached,
and 99/141 submissions, with the same numbers of completed reads in this
short run. Pinned candidates accounted for
11,858/11,853 of the uncached totals, about 96%; the setting-2 no-slot count
was slightly higher at 11,899. This points to pinned-slot pressure as a
common selection outcome in this diagnostic, but does not show that changing
prefetch improves speed.

Both sweeps are short sequential runs, not controlled benchmarks. The larger
six-prompt run had lower aggregate throughput as the setting increased; the
single Python diagnostic does not resolve that trend. Install wall is worker
read/install elapsed time, not physical SSD time. Completed reads may be
served by the OS page cache. Metal segments combine command-buffer intervals,
and gaps are timestamp differences rather than proof of device idle. Treat
the counters and per-opportunity ratios as observations, not causal evidence.

### Phase 4B repeat

The repeated six-prompt bundle is
`profiling/prefetch-runs/20261219-233412-4f4206/`; it used the same settings,
28 extra protected slots, MTP profile and 1,000-token caps. Exact content,
reasoning, finish reason, completion-token and draft-counter parity passed for
all prompts. Weighted throughput was 28.90, 32.43 and 32.62 tok/s for settings
0, 1 and 2. Settings 1 and 2 had 1,860/673 and 2,466/1,000 multi-row
reads/uses, with 278 and 344 wasted reads. This direction differs from the
first sequential pass (30.07, 29.61 and 26.21 tok/s), where throughput fell as
the setting increased. The repeated pass confirms run-to-run variation; these
sequential observations do not isolate a setting effect.

Raw multi-row profile counters show that nearly all uncached candidates were
excluded because all recent candidate slots were occupied by pinned experts:
257,332 of 263,374 uncached candidates (97.71%) at setting 1 and 257,199 of
263,254 (97.70%) at setting 2. Pinned-out candidates were all no-slot cases
at setting 1 and 99.74% of no-slot cases at setting 2.

| Prompt | Pinned / uncached, setting 1 | Pinned / uncached, setting 2 | Pinned share, setting 1 / 2 |
|---|---:|---:|---:|
| Python LRU cache | 40,483 / 41,504 | 40,481 / 41,501 | 97.54% / 97.54% |
| Math reasoning | 40,380 / 41,162 | 40,371 / 41,149 | 98.10% / 98.11% |
| Creative writing | 41,594 / 42,517 | 41,590 / 42,510 | 97.83% / 97.84% |
| Long JSON | 47,895 / 49,017 | 47,874 / 48,996 | 97.71% / 97.71% |
| General knowledge | 41,610 / 42,767 | 41,596 / 42,759 | 97.29% / 97.28% |
| Code debugging | 45,370 / 46,407 | 45,287 / 46,339 | 97.77% / 97.73% |

The per-prompt pinned share ranged from 97.28% to 98.11%. This points to
capacity pressure in this workload; it does not show that increasing staging
slots would improve throughput. Read and pinned-out counters are software
decisions and do not measure physical SSD activity.

## Phase 5: verification staging

The staging experiment uses CPU-owned buffers for lookahead payloads. With
one or two staging slots, allocated buffers totaled about 45.1 or 90.2 MiB
across layers. On a target demand match, the runtime waits for the matching
CPU read if it is still in flight, copies its payload into the ordinary
assigned demand slot, then uses the normal Metal ticket publication path. The
existing pinned-cache mapping remains unchanged; staged payloads unused by
demand are discarded. `staging_bytes` is byte-cycle accounting and should not
be read as allocated memory.

The smoke bundle
`/private/tmp/moeshift-stage-smoke.boKcU2/runs/20261220-005143-5f072d/`
passed parity validation for two prompts capped at 48 tokens, in one
`0→1→2` round. Weighted draft acceptance was 79.2% for each setting.

| Staging slots | Decode tok/s | Submitted | Hits | Misses | Wasted | Wait us | Copy us | Staging byte-cycles |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20.31 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 20.98 | 1,297 | 689 | 9,566 | 608 | 0 | 31,955 | 1,750,122,496 |
| 2 | 21.13 | 2,376 | 1,204 | 9,051 | 1,172 | 1,107 | 55,068 | 3,500,244,992 |

This is a short smoke run, not a speed comparison. The three throughput
values do not establish a staging-slot performance effect. Repeat the
alternating full experiment with:

```sh
python3 profiling/staging.py --thermal
```

The repeated two-round bundle
`profiling/staging-runs/20261220-010041-c8c248/` completed all six runs with
parity validation passing. It used the `0→1→2` order, then `2→1→0`; weighted
draft acceptance was 65.6% in every run.

| Staging slots | Round 1 tok/s | Round 2 tok/s | Aggregate tok/s | Submitted | Hits | Staging misses | Wasted | Wait us | Copy us | Staging byte-cycles |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 29.41 | 32.10 | 30.69 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 30.00 | 30.35 | 30.18 | 174,636 | 77,106 | 884,359 | 97,530 | 587,592 | 2,939,163 | 246,341,566,464 |
| 2 | 28.97 | 30.99 | 29.95 | 289,480 | 122,976 | 838,488 | 166,504 | 665,957 | 4,627,541 | 492,683,132,928 |

Staging activity increased with the configured slot count, while throughput
varied between rounds and was not consistently higher with staging enabled.
Peak worker RSS was 7.00/6.26/5.82 GiB for 0/1/2 slots; minimum free memory
was 22/22/21%. Maximum per-run swap growth was 280.2/24.3/307.9 MiB, so the
two-slot runs had substantial variation. All optional thermal snapshots were
captured without a warning. The resident payload figures remain mmap residency
proxies, and `staging_bytes` remains summed byte-cycle accounting, not a
measurement of peak buffer allocation. This paired bundle does not establish
a staging throughput effect.

## Phase 6: Metal operation-profiler overhead

`profiling/metal.py` measures profiler overhead with alternating off/on then
on/off MTP rounds. It fixes 28 extra protected slots, verification prefetch 0,
staging 0 and native MTP instrumentation on; only
`LLAMA_MOE_METAL_OP_PROFILE` changes. The runner checks output, exposed
reasoning, finish reason, generated and draft-token counts, and effective
configuration parity. It also requires baseline operation counters to be
zero, diagnostic category counts and durations to reconcile with timestamped
GPU segments, complete timestamp coverage, zero overflow, and nonzero router,
resident and missing segments.

The diagnostic report groups operation ranges by category and by verification
rows/accepted count, and reports each category's share of measured GPU segment
time. In the observed Qwen4 graph, shared work interleaves the resident range,
so there is no separate shared timing; that work remains in resident or other
ranges. Baseline scheduling is unchanged; diagnostic profiling uses split
operation encoding for attribution. Labels describe potentially mixed encoded
intervals, not isolated kernel costs. Per-prompt throughput is shown for every round with range and
coefficient of variation; memory, swap, resident-payload proxy, optional
thermal/frequency samples and existing MTP draft/rollback phase timers provide
context. Run it locally with `python3 profiling/metal.py --thermal`; a short
wrapper can be supplied with `--config` and `--rounds 1`. No full Phase 6
profiler run is included in this evidence set, so there is no measured profiler
overhead or speed conclusion here.

## Protected decode-cache sweep

The six-prompt MTP sweep held the configuration above fixed and changed only
`LLAMA_MOE_PROTECTED_SLOTS`. These values are *extra* protected slots; the
packed Qwen4 runtime reports four additional base slots. The table is ordered
by configured slot count; the sweep report ranks runs by weighted decode
throughput. Every run completed, matched the six-extra-slot
run's content and exposed reasoning, and had complete memory monitoring.

| Extra slots (runtime total) | Decode tok/s | Cache hits | Overflow / token | Loaded MB / token | Target verify ms / cycle | Worker RSS GiB | Min free memory | Swap growth |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 (10) | 29.70 | 52.39% | 71.84 | 156.70 | 65.520 | 5.00 | 28% | -8 MiB (peak 0) |
| 10 (14) | 29.95 | 57.15% | 65.18 | 140.78 | 64.912 | 4.95 | 27% | 0 |
| 14 (18) | 30.06 | 61.22% | 59.39 | 127.19 | 64.630 | 4.88 | 26% | 31 MiB |
| 20 (24) | 30.22 | 66.36% | 52.01 | 110.11 | 64.251 | 4.89 | 25% | 196 MiB |
| 28 (32) | 31.07 | 71.90% | 43.87 | 91.81 | 62.206 | 5.05 | 25% | 256 MiB |
| 36 (40) | 31.57 | 76.31% | 37.32 | 77.29 | 60.982 | 5.32 | 21% | 574 MiB |

The tested points show throughput and cache-hit rate increasing as the protected
cache grows, while misses/overflow and target verification time per cycle fall.
The largest tested cache also had the lowest free-memory reading and greatest
swap growth. This is one ordered sweep, so it does not establish a generally
optimal slot count or a causal speedup independent of run order, memory pressure
and thermal or background activity. Byte counters are software-accounted expert
payload; reads can come from the OS page cache and do not measure physical SSD
traffic. Worker RSS is not GPU memory use.

The sweep ran in increasing slot order (6, 10, 14, 20, 28, 36), so slot size is
confounded with run order and accumulated memory pressure. On this 18 GB host,
28 extra slots are a useful observed tradeoff: 31.07 tok/s (98.4% of the
36-slot result), 25% minimum free memory and about 256 MiB swap growth, versus
21% and about 574 MiB for 36 slots. This is a candidate setting to repeat under
alternating run order, not a generally established optimum.

## Long-context memory run

The separate context test used an M3 Pro with 18 GB unified memory, MTP off,
Q8_0 K/V cache, 256 prefill slots, a 12-slot decode window, lookahead depth 3
and six protected slots. Requests disabled Qwen thinking and generated two
tokens each. The server was configured for a 409,600-token context and
1,800-second request timeout. Prompt sizes below are API-reported counts.

| Prompt tokens completed | Result | Elapsed |
|---:|---|---:|
| 4,091 | Passed | 11 s |
| 8,179 | Passed | 20 s |
| 16,383 | Passed | 43 s |
| 32,763 | Passed | 1 min 58 s |
| 65,523 | Passed | 5 min 48 s |
| 81,903 | Passed | 9 min 10 s |
| 98,311 | Passed on retry | 12 min 8 s |
| 131,071 | Passed | 19 min 1 s |
| 147,451 | Passed on clean retry | 23 min 12 s |
| 163,840 target | User-cancelled before response | About 13 min |

At 147,451 tokens, free system memory briefly reached about 25%, worker physical
footprint peaked around 5.8 GiB, and swap grew by about 460 MiB. At 131,071,
free memory briefly reached about 33% and swap stayed near its starting level.
The first 98K attempt hit the 600-second request timeout and succeeded after
the timeout was raised; the initial 147K attempt stopped at the conservative
memory guard and succeeded when retried. The 163,840-token run did not complete,
so the configured context size is not a demonstrated usable maximum. See
`build/pr27-evidence/QWEN4-MEMORY-TEST.md` for the full conditions and caveats.

## Reproducing on the local test setup

The profiling scripts, model files, expert files, run captures and memory-test
scripts are local ignored data; they are not included in a checkout. A local
build of `build/bin/moeshift`, the Qwen4 GGUF and prepared expert files are
required. Edit `profiling/qwen4.json` so its model and expert paths point to
those local files. With the server port from `profiling/config.json` free, the
paired runs and analyzer are:

```sh
python3 profiling/run.py off
python3 profiling/run.py on
python3 profiling/analyze.py --latest
```

To repeat Phase 1's profiling-disabled control pair, use
`python3 profiling/run.py off --no-profile` and
`python3 profiling/run.py on --no-profile`. The cache sweep and its no-server
configuration check are:

```sh
python3 profiling/sweep.py --dry-run
python3 profiling/sweep.py
```

For the memory test, configure the local Qwen4 server for a 409,600-token
context, 1,800-second timeout and the MTP-off settings above, start it on
`127.0.0.1:18080`, then run the ignored local scripts
`python3 build/pr27-evidence/qwen4-memory-sweep.py` and, for the extended
requests, `python3 build/pr27-evidence/qwen4-memory-extended.py`. The original
JSON captures are also under the ignored `build/pr27-evidence/` directory.

## Limits and next measurements

These paired runs do not isolate every source of variation: run order was
sequential, profiling was either enabled or disabled as shown, and thermal and
background conditions were not recorded. Each `off`/`on` pair changes the
speculative mode, so its speed difference is an end-to-end observation for
that pair; it does not isolate the effect of MTP from run-to-run variation.
The profile-disabled control is a separate single pair and does not establish
profiler overhead. The cache sweep has one run per setting. The memory result
establishes completion through 147,451 tokens on the tested M3 Pro, with
materially less headroom near the maximum.

The optional dStreamer path is not integrated or tested. A separate 32-token
Python smoke request validated the newer Metal accounting, but is too small to
measure performance:

| Mode | Decode cycles | Valid GPU timestamps / tagged submissions | Profile tag drops |
|---|---:|---:|---:|
| MTP on | 12 | 492 / 492 | 0 |
| MTP off | 31 | 1,271 / 1,271 | 0 |

In that MTP-on smoke, layer 39's packed loaded bytes (228,433,920) reconcile
with completed read bytes (141,926,400) and resident-page bytes (86,507,520).
The longer Phase 2 profile above ended at `llama_decode` return and did not
capture all asynchronous reads for its final layer, so its `read_bytes` and
resident-page counts are incomplete.

The GPU segment sum is the total duration of tagged command buffers with valid
timestamps; coverage is measured buffers divided by tagged submissions. A
segment can combine a late expert range with following router and resident work.
The initial command buffer is counted in request and verification-group totals
under global layer `-1`, since it includes graph-prefix and first-layer work;
per-layer sums therefore need not equal request totals. Gap timings include
only intervals between consecutive valid segments in the same cycle. They are
not full device-idle or wall-clock decode time. Tag overflow counts dropped
profile tags, not cache spill overflow. The counters do not report GPU memory.
See the [expert-I/O profile reference](expert-io-profile.md) for field
semantics. A next performance pass should collect these timings alongside
repeated, alternating cache-size runs on a recorded hardware and thermal setup.

## Phase 6D timestamp-coverage audit

The earlier Metal profiler bundle at
`profiling/metal-runs/20261220-025857-ac3944/` remains unchanged. Its report
correctly failed because submitted GPU segments exceeded segments with valid
timestamps. In round 1, 731,707 of 731,724 submitted segments were measured
(17 without a measured timestamp, 99.9977% coverage); round 2 measured 731,711
of 731,724 (13 without a measured timestamp, 99.9982%). Across the two rounds,
30 of 1,463,448 submitted segments were unmeasured. The saved schema did not
distinguish completed-but-invalid timestamps from command-buffer status errors,
or attribute those 30 segments to operation categories. Their durations cannot
be recovered from this bundle.

There were 2,604 verification cycles in each profiled round. The observed
category distribution matched the expected counts per cycle except for the
same timestamp coverage deficits:

| Category | Expected segments/cycle | Round 1 measured | Round 2 measured |
|---|---:|---:|---:|
| router | 40 | 104,155 (5 short) | 104,158 (2 short) |
| resident | 40 | 104,160 | 104,160 |
| missing | 40 | 104,160 | 104,160 |
| aggregate | 40 | 104,160 | 104,160 |
| attention | 39 | 101,556 | 101,556 |
| shared | 0 | 0 | 0 |
| output | 1 | 2,604 | 2,604 |
| other | 81 | 210,912 (12 short) | 210,913 (11 short) |

The `missing` category itself was fully counted at 40 segments per cycle. The
30-segment shortfall appears in the category totals as 7 router and 23 other
segments, but the old bundle has no lost-category counters, so that is only a
count reconciliation and does not prove where the invalid timestamps
originated. All other category counts match across rounds; round 2 measured
four additional segments (three router and one other). Category duration sums
match each round's measured GPU duration. The paired throughput observations
were 29.05/31.05 tok/s in round 1 and 32.57/32.90 in round 2; variation between
rounds and incomplete timestamp coverage limit overhead interpretation.

The current `profiling/metal.py` schema records `metal_gpu_timestamp_invalid`
and `metal_gpu_command_error`, plus per-category `lost` counts across the
original eight and ten expanded labels. It emits `PASS WITH WARNINGS` only
when invalid timestamps reconcile, request coverage is at least 99.9%, group
coverage is at least 99%, and overflow, command errors and other reconciliation
checks are clean. It never infers a duration for an invalid timestamp. Older
bundles retain blank values for metrics that were not recorded; the new
counters cannot be retroactively populated for the audit bundle above.

The earlier report's measured GPU-time shares were router 0.3%, resident
22.9%, missing 8.7%, aggregate 2.1%, attention 50.2%, output 11.8% and other
4.1%; shared had no separate timing. Those `attention` and `output` buckets
predate the newer breakdown and are broad leftover ranges, so they cannot be
used to reconstruct the categories below.

The `full` and `linear` groups contain the work left after extracting
recognized QKV, convolution, recurrent state, normalization and projection
ranges. The `hc` group covers hyperconnection mixing. The `gate` group
measures only the next router's logit projection, excluding softmax and
expert selection. The `vocab` group measures the final vocabulary projection.
See the [counter definitions](expert-io-profile.md) for exact boundaries. `attention`
continues to mean the remaining `post-ffn_out` tail through the next map, while
`output` is the remaining `result_output` suffix. Enabled requests must record
nonzero `vocab` segments and at least one of the new attention-decomposition
categories. Categories with unavailable or zero counts stay unavailable; no
duration is reassigned to them from `attention`, `output` or `other`.
