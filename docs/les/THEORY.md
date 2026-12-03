# Theory and measurements: 18 GB M3 Pro

Working record for the machine addressed by the
[optimisation plan](optimisation-plan-m3-pro.md). It separates arithmetic from
measurement: a number is either a published specification, a value read from an
experiment record, or a measurement taken on this machine on the date shown.
Nothing here is a claim of improvement over the shipped configuration.

## Machine

| Item | Value |
|---|---|
| Chip | Apple M3 Pro, 12-core CPU (6 performance + 6 efficiency), 18 GB unified memory |
| Model identifier | Mac15,7 |
| Memory bandwidth (Apple) | 153.6 GB/s |
| Usable copy bandwidth | measured single-thread `memcpy`: 18.6 GiB/s (37.2 GiB/s read+write) |
| Storage | internal NVMe SSD, APFS |
| GPU memory limit | `iogpu.wired_limit_mb` default ≈ two thirds of RAM |

The 18 GB configuration shipped with two CPU/GPU bins. This is the 12-core CPU
bin; record the actual bin with `system_profiler SPHardwareDataType` before
comparing absolute numbers with another machine.

## Gap identity

Per generated token:

```text
T_token       = T_gpu + T_host + T_io_exposed
T_io_exposed ≥ miss_bytes_per_token / effective_bandwidth
T_host        = pmgmt + per-layer synchronisation and copy
```

The instrumentation that supplies each term is described in
[instrumentation](instrumentation.md). The published baseline for Inkling 2 Mini
UD-Q4_K_XL (17.6 GB GGUF, default preset) on this machine is:

| Quantity | Value | Source |
|---|---:|---|
| Decode, short prompt, 128 output tokens | 4.69–4.85 tok/s (210–215 ms/token) | experiment JSON |
| Decode, 16 384-token context | 4.31 tok/s, 415.6 MB expert bytes/token | experiment JSON |
| Decode, 65 536-token context | 5.06 tok/s, 514.7 MB expert bytes/token | experiment JSON |
| Prompt processing, 8 192 tokens | 159–166 tok/s | experiment JSON |
| Prompt processing, 16 384 tokens | 125.7 tok/s | experiment JSON |
| Expert bytes per generated token | 334–515 MB | `io.expert_bytes_per_generated_token` |
| Implied application read rate | 1.6–2.6 GB/s | bytes × tok/s |
| Peak worker physical footprint | 9.90–10.17 GB | experiment JSON |
| Memory pressure during the run | level 2 (warning) | experiment JSON |
| Power source in those runs | battery, 95% | experiment JSON |

Those runs therefore describe a battery baseline. A new baseline on AC power is
the first experiment in the plan; the numbers above are not a target.

## Instrumented smoke run

One run while checking the new instrumentation (Inkling 2 Mini, 4,096-token
context, 8 generated tokens, prewarm table of 15 experts per visit): 5.0 tok/s
(199 ms/token), 2,010 decode hits versus 678 misses (75%), achieved read
parallelism 3.6 with four I/O threads, peak footprint 6.1 GB. This is a single
smoke run, not a benchmark and not an improvement claim; it shows that the
summary fields are populated and consistent with the published baseline.

## Storage microbenchmark

Measured 2026-12-01 on the internal SSD, 2.85 MB reads, `F_NOCACHE=1`, 32 reads
per point, single process:

| Queue depth | Random MB/s | Sequential MB/s | Random p50 (ms) |
|---:|---:|---:|---:|
| 1 | 2 760 | 3 087 | 0.9 |
| 2 | 7 596 | 7 521 | 0.7 |
| 4 | 10 955 | 10 385 | 1.0 |
| 8 | 11 196 | 11 457 | 1.9 |
| 16 | 8 719 | 11 477 | 4.1 |

The application-level curve is not the drive. A 10-second random read loop
reported 7.3 GB/s from `pread` while `iostat -d disk0` reported about
1.0 GB/s sustained for the same interval, so most reads were served by the
unified buffer cache even with `F_NOCACHE`. Two consequences:

1. `expert_bytes_per_generated_token` is a runtime-read counter, not physical
   storage traffic. The page-cache share must be measured with `iostat` before
   changing `F_NOCACHE` or sizing the cache from those bytes.
2. The drive contribution observed here is about 1.0 GB/s sustained, which is
   consistent with the 1.6–2.6 GB/s implied application rate once cached reads
   are mixed in. A queue depth of four already saturates this measurement; more
   I/O threads are not automatically better.

## Ceilings

`bytes_per_expert` from `manifest.json` gives the exact per-layer expert stride.
The documented preset values are:

| Preset | Expert bytes per routed site | Routed sites | All-miss bytes/token (top-8) | RAM per slot across layers |
|---|---:|---:|---:|---:|
| Qwen 3.8 Flash Next, IQ3_XXS | 1.746 MB | 48 layers | 670 MB | 83.8 MB |
| Qwen3.6-35B-A3B, UD-Q6_K_XL | 2.847 MB | 40 layers | 911 MB | 113.9 MB |
| Inkling 2 Mini, UD-Q4_K_XL | 9.62 MB | 24 pooled blocks (48 visits) | 1 847 MB | 230.9 MB |

At a hypothetical 4 GB/s of effective read bandwidth and a 78% hit rate:

| Preset | Miss bytes/token | Tokens/s at 2 GB/s | at 4 GB/s | Memory-bandwidth bound? |
|---|---:|---:|---:|---|
| Flash Next IQ3_XXS | 147 MB | 14 | 27 | no (≈6.5 ms of DRAM traffic) |
| Qwen3.6 Q6_K_XL | 200 MB | 10 | 20 | no (≈8.8 ms) |
| Inkling Q4_K_XL | 406 MB | 5 | 10 | no (≈17 ms) |

The measured Inkling baseline (4.8 tok/s, 334 MB/token) sits where a 1.6–2 GB/s
application read path predicts. That is the argument for treating I/O bytes and
I/O scheduling as the first-order levers and kernels as the last.

## Not measured yet

- GPU copy bandwidth through a 4 GB `MTLBuffer` (the `memcpy` number above is a
  CPU upper bound, not the Metal path).
- `mul_mat_id` throughput at 2048 × 8 × 576 for the real quantization.
- The `SKIP_READ` structural floor, and the split of `T_token` into `T_gpu`,
  `T_host` and `T_io_exposed` on the current build.
- A Metal System Trace profile of a decode step.

These are the remaining Phase A measurements. No tuning decision below the
storage section should be read as validated until they exist.

## Inkling UD-Q2_K_XL prompt lookup pilot

The 2 December 2026 source build used base `4f8891ed647a` with the local LES
and prompt lookup changes. The target was Unsloth revision
`8078d149286eec7193795413b9e0643da6d11fa1`. The 9,138,716,608-byte GGUF had
SHA-256 `b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1`.
The 7,888,306,176-byte pack passed full metadata and byte verification for
48 tensors. The generated manifest SHA-256 was
`7ca155be77b5a65dca0a422967bff63346925078d33e1f731ba111934f5f0b66`.

The serial and speculative HTTP checks matched greedy token IDs during
three-row shared-bank and decode-window passes, with natural proposals,
forced full acceptance, and forced rejection at each position. A separate
decode-window run forced rejection at the second proposal after a 1,829-token
prompt and reproduced the serial continuation after checkpoint restore and
replay.

The 8,192-token context check exercised a 5,989-token prompt and the same
forced second-position rejection. All 10 output token IDs matched serial
decoding. The peak worker footprint sampled in that check was 5.24 GiB.

The initial paired pilot preceded the greedy stability fallback. It used AC
power, a 4,096-token context, Q8 KV, 256-token
microbatches, a 128-slot prefill bank and zero retained shared slots. Both
arms used 21 decode slots plus three lookahead slots and one protected slot
per visit. The candidate enabled `ngram-simple` with two proposals. Each
workload used six serial–candidate–serial triplets, one warmup per worker,
prompt caching disabled and 24 emitted tokens per request. The worker used
the preset's default expert-window parking behavior between requests.

The engine reported 3.600 GB of allocated expert cache with that budget and
3.089 GB with the stock budget. Both figures include the shared bank and all
physical decode windows.

| Workload | Median decode tok/s, serial → lookup | Paired decode ratio and 95% interval | Paired end-to-end ratio |
|---|---:|---:|---:|
| Repeat a span | 9.79 → 15.13 | 1.52× (1.49–1.55) | 1.28× |
| Complete a matching code edit | 8.64 → 11.67 | 1.35× (1.33–1.41) | 1.18× |
| Answer a short question | 9.00 → 11.30 | 1.27× (1.26–1.29) | 1.22× |

All timed outputs matched their serial controls. Peak combined measured
footprint was 5.05 GiB. Memory pressure remained normal and swap usage fell
from 4,257 MiB to 4,209 MiB during the pilot. The code-edit candidate requested
a median 348 MB of demand reads per emitted token, compared with 278 MB for
serial. Logged lookahead traffic was 0 MB per token for lookup and 71 MB per
token for serial. System-wide block read counters increased by a median
3.10 GB from the first token to completion in the candidate runs. Those
counters include activity outside the worker.

The initial 64-token code-edit trial exposed a divergence at emitted token 29
in both verification banks. Stock and widened serial windows agreed. At the
divergence, the serial top-two logit margin was 0.0723 and the margin after
batched history was 0.0116. The server uses a serial reference checkpoint to
replay the committed prefix when scores are close. This fallback addresses
the observed divergence empirically. The serial and multi-row Metal kernels
can round differently, so exact parity across arbitrary inputs remains a
qualification question.

With the fallback in place, stock serial, widened serial, shared-bank lookup
and decode-window lookup returned the same 64 IDs. Each candidate verified
27 target rows, accepted 16 proposals and replayed 25 previously committed
inputs when the stability check switched the request to serial decoding.

## Post-fallback paired check

A 3 December 2026 run repeated the paired procedure with the fallback code on
the same Q2_K_XL target and pack. The serial control used the candidate's
21 decode slots, three lookahead slots and one protected slot, the same 4,096
token context, Q8 KV, 256-token microbatches and 24 emitted tokens. Six
serial–candidate–serial triplets per workload, AC power, prompt caching
disabled. The candidate accepted every proposal in these short requests and
never invoked the stability fallback.

| Workload | Paired end-to-end ratio and 95% interval | Paired decode ratio and 95% interval |
|---|---:|---:|
| Repeat a span | 1.24× (1.11–1.31) | 1.41× (1.37–1.50) |
| Complete a matching code edit | 1.11× (1.04–1.18) | 1.26× (1.21–1.31) |
| Answer a short question | 1.12× (1.05–1.17) | 1.19× (1.13–1.21) |

All timed outputs matched their serial controls. Peak combined footprint was
5.08 GiB. The 24-token code-edit end-to-end gain is below the proposed 15%
gate; prefill and checkpoint capture are a large share of these short requests.

A 128-token code-edit run is the harder case. With two proposals and three
verification rows, the candidate matched serial IDs in every pair but hit the
stability fallback once per request, replayed 25 committed inputs (about
2.6–2.9 s) and ended slower than serial: decode ratio 0.88× (0.86–0.93),
end-to-end 0.90× (0.87–0.95). With one proposal and two rows the candidate
diverged from serial at emitted token 28, before the fallback fired; that
width is not qualified for this workload. The near-tie at that position has a
serial top-two margin of 0.072, and the candidate's slightly different batched
history changes the local margin enough that a threshold on the candidate's
own scores does not reliably catch it.

No performance profile is recommended from these results. The functional
prototype preserves the shorter qualification panel, but exact parity and a
net gain on longer code edits remain open. The fallback restores a committed
prefix; it does not reproduce every serial floating-point path.
