# MoEShift implementation and experiment plan for Inkling 2 Mini

Use the cached **Unsloth UD-Q4_K_XL as the primary model**. Find the fastest configuration at each tested context depth, then select the deepest one that still delivers acceptable decode speed, first-token latency, and memory pressure on this Mac. Use the cached **AtomicChat AD-IQ1_S** for quick iteration and as a separate low-memory option. Every experiment keeps both GGUFs byte-for-byte unchanged.

The implementation order is **reusable benchmark runner → stock baseline → JSON tuning → profiling → targeted runtime changes**. This gives future agents a stable way to evaluate patches before changing the runtime.

## 1. Starting point on this laptop

The target is an **M3 Pro MacBook Pro with 18 GB of unified memory**, 6 performance cores, 6 efficiency cores, and an 18-core GPU. About **21 GiB was free** on the volume holding the cache and checkout when this plan was written. The checkout at `4f8891e` already supports Inkling SSD streaming. Use a Release Metal build from that revision as the reference binary and give the runner its explicit path. [Build instructions](build.md) · [Supported architectures](supported-architectures.md)

| Cached model | GGUF size | Extra space for packed experts | Role |
|---|---:|---:|---|
| Unsloth `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 16.42 GiB | 14.71 GiB | Primary model and acceptance benchmark |
| AtomicChat `Inkling-2-Mini-AD-IQ1_S.gguf` | 6.41 GiB | 5.10 GiB | Fast smoke tests by direct GGUF loading, plus a separate streaming comparison if disk space permits |

The packed sizes come from the actual routed tensor metadata in both files. The Unsloth file uses NVFP4 and Q8_0 routed tensors. The AtomicChat file uses IQ1_S gate/up and Q2_0 down tensors, so it exercises different Metal kernels. A speedup on IQ1_S needs confirmation on the Unsloth file. AtomicChat lists IQ1_S as its smallest published model in this set. [Unsloth model card](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) · [AtomicChat model card](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF)

1. Put absolute cached GGUF paths in local benchmark profiles. Both files are under `~/.cache/huggingface/hub/`.

   | Model | Path relative to the Hugging Face cache |
   |---|---|
   | Unsloth | `models--unsloth--Inkling-2-Mini-GGUF/snapshots/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_XL.gguf` |
   | AtomicChat | `models--AtomicChat--Inkling-2-Mini-GGUF/snapshots/309509848b3151419aa26d069eb03db57fd29a00/Inkling-2-Mini-AD-IQ1_S.gguf` |

2. Start with **IQ1_S direct loading** at a small explicit context while preparing the benchmark runner. Use the same localhost MoEShift server and its existing ordinary GGUF configuration. Verify IQ1_S inference on this checkout before relying on it for smoke tests.
3. Prepare **only the primary expert pack first**. Reuse a verified pack for the exact GGUF if one is available. Otherwise use `tools/moe/experts.py extract` and full `verify` in a dedicated directory. Both packs together would leave roughly 1 GiB free at the observed disk capacity, before build outputs and logs. Record free space before extraction and before the benchmark. [Expert preparation tool](../tools/moe/experts.py) · [Configuration reference](../configs/README.md)

### Set the context target from actual memory use

Both GGUF headers advertise **1,048,576 tokens**. The model executes 48 visits over 24 physical blocks. Loop visits can share expert weights and decode windows, and each visit keeps its own attention and short-convolution state. Eight visits use full attention. From the cached dimensions and the preset’s Q8_0 K/V format, those eight visits alone require approximately **17 KiB per occupied token**. [Inkling graph](../src/models/inkling2-loop.cpp) · [KV cache implementation](../src/llama-kv-cache.cpp) · [Model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

| Occupied context | Estimated full-attention K/V only |
|---:|---:|
| 32 Ki tokens | 0.53 GiB |
| 64 Ki tokens | 1.06 GiB |
| 128 Ki tokens | 2.13 GiB |
| 256 Ki tokens | 4.25 GiB |
| 512 Ki tokens | 8.50 GiB |
| 1 Mi tokens | 17.00 GiB |

Sliding-window KV, resident weights, Metal scratch, expert buffers, checkpoints, and macOS add to those figures. A KV growth step can briefly hold both the old and new buffers. **Validate 64 Ki first, then test 96, 128, 192, and 256 Ki as memory and latency permit.** Record the longest successful context and the longest context that meets the interactive performance criteria. Validate each context with an actual prompt and continuation. [MoEShift memory model](architecture.md)

## 2. Build the reusable testing mechanism once

Extend the standard-library Python runner in `benchmarks/run.py` with an opt-in local experiment suite. Reuse its process ownership, occupied-port check, health polling, timing validation, and report writing. Preserve the existing community benchmark and its report format. The experiment suite should accept a binary, a suite, a model profile, and an output directory. A comparison command should consume two saved reports so agents can evaluate a patch without writing scripts or rerunning the reference. Runtime settings belong in MoEShift JSON. The suite supplies workloads and materializes temporary profile variants from that JSON. [Existing runner](../benchmarks/run.py) · [Fake-server tests](../tests/test-benchmarks.py)

| Suite | What it runs |
|---|---|
| **Smoke** | Fast fake-server checks and a small IQ1_S real-model run. Check localhost startup, model discovery, deterministic text completion, chat, SSE completion, cancellation, and a successful request after cancellation. |
| **Performance** | Fixed token counts for short, 8 Ki, 32 Ki, and near-limit contexts. Measure 128 generated tokens during screening and 512 for finalists. Use both a code/log fixture and a prose fixture to exercise different routing patterns. |
| **Context** | Run the context ladder with output headroom. Check actual processed prompt tokens, requested output length, clean completion, and retrieval of known values near the beginning, middle, and end. Include a case that crosses a KV growth boundary and an over-limit request. |
| **Conversation** | Run realistic coding-agent conversations with incremental turns, a shared prefix, and a changed suffix. Compare prompt caching and checkpoint settings, including cached continuation versus freshly evaluating the same conversation. |
| **Compare** | Compare matching model, workload, occupied depth, and cache conditions across two reports. Show speed, latency, and footprint deltas, and identify failed, skipped, or incomparable cases. |

For exact-length measurements, send a saved array of token IDs for the selected GGUF to `/v1/completions`. Validate the actual processed count and use a fixed continuation length for throughput. Use `/v1/chat/completions` for template, reasoning, tool-call, and realistic conversation cases, with reasoning settings pinned per suite. Keep prompt caching off in the throughput suite and measure prefix reuse separately. The public MoEShift router already exposes both completion routes. [Router routes](../tools/server/server-les-router.cpp) · [Completion prompt parsing](../tools/server/server-common.cpp)

Each local report should capture the following.

- **Identity and conditions.** Git revision, build flags, GGUF snapshot, expert manifest identity, effective JSON settings, fixture hash, macOS version, power mode, and free disk space.
- **Performance.** Prefill tok/s, decode tok/s, streaming time to first content token, inter-token latency, end-to-end time, and actual input, cached, and generated token counts. Record worker startup separately because the router loads the model on first inference.
- **Memory and I/O.** Peak worker physical footprint where available, process RSS as a fallback, system memory pressure and swap change, KV allocation and growth events, expert bytes read per token, cache hits, and demand-read wait time. Label runtime read bytes separately from physical SSD traffic.
- **Outcome.** Pass, unsupported configuration, timeout, memory pressure, truncation, correctness mismatch, or interrupted run. Keep partial experiment results so the next agent can resume the ladder. Unit-test SSE parsing, report comparison, timeout and cleanup paths, and count mismatches with the fake server.

## 3. Establish the baseline and tune existing JSON settings

Use the checked-in Inkling preset as the first Unsloth reference. It uses a 65,536-token context, Q8_0 K/V, Flash Attention on, 3,072-token prefill batches, a 128-slot prefill bank, a zero-slot retained shared decode bank, and 6 protected slots per visit. Start throughput measurement at short and 8 Ki actual occupancy, then fill the configured context with room for the response. Keep GPU placement and weight precision fixed for the initial sweep. [Inkling preset](../configs/inkling-2-mini.json)

| Order | Sweep | Decision |
|---|---|---|
| 1 | **Prefill batch** `512, 1024, 1536, 2048, 3072` with the 128-slot bank. Compare pipeline on/off for the best two sizes. | Minimize first-token latency subject to peak memory. A smaller batch reduces scratch and can reread experts more often. Keep the 128-slot bank during long-prompt tuning because a graph can require all 128 experts. |
| 2 | **Protected slots** `0, 3, 6, 9, 12`, with window `12`, prediction depth `3`, and prefetch enabled. Compare prefetch read counts `1, 2, 3` on the best memory-feasible settings. | Keep changes that reduce exposed read wait or improve decode. The looped windows pool capacity across visits, so measure allocated bytes and pressure alongside hit rate. For a prefetch-off control, set protected slots to `0` in both arms. |
| 3 | **Threads** `4, 6, 8, 12` and **GPU keepalive** on/off as separate paired tests. | Keep the settings that sustain decode on the M3 Pro. Include a longer run with the usual editor and browser open. The repo’s positive keepalive observation came from M4 Pro. |
| 4 | **Context and checkpoint controls.** Run the depth ladder with the two best candidates. Compare `ctx-checkpoints` `0` and `1` in the repeated-turn suite. | Preserve the best balance of context depth, uncached first-token latency, and repeated-turn latency. |
| 5 | **Optional runtime KV format.** Keep Q8_0/Q8_0 as the reference. If KV capacity limits the ladder, test Q5_0/Q5_0 and Q4_0/Q4_0 with Flash Attention. | These settings change only transient attention state. Promote a smaller KV format only after checking Metal execution, long-context retrieval, and coding fixtures against the same GGUF at Q8_0. The current Metal implementation requires matching K and V types. |

Keep sweeps small. Change one factor at a time, then combine the winners and rerun against stock at the same occupied depth. Warm the worker before collecting three screening repetitions. For finalists, alternate reference and candidate in at least five paired runs and publish individual measurements with the medians. Label fresh-worker measurements separately because restarting the process can leave the macOS file cache warm. [Adaptive prefill](les/adaptive-prefill.md) · [Protected decode cache](les/protected-decode-cache.md) · [GPU keepalive](les/gpu-keepalive.md)

## 4. Implement runtime changes in bottleneck order

**First, make the bottleneck measurable.** Add low-overhead per-request summaries where existing logs lack enough detail. Capture demand reads, useful and unused prefetches, exposed GPU wait, graph scratch by phase, KV growth events, and full-attention time at two occupied depths. Use a matched profiling run with Metal System Trace to locate CPU work, GPU gaps, and memory peaks. Use unprofiled runs for final timings. [Expert scheduler](../src/llama-moe-slot.cpp) · [Apple Metal profiling tools](https://developer.apple.com/metal/tools/) · [Upstream lookahead scheduling](https://github.com/tc-mb/llama.cpp-omni/blob/master/docs/les/lookahead-expert-scheduling.md)

1. **Reduce deep-context prefill scratch if it limits the context ladder.** Inkling already uses a tiled Metal path that looks up relative bias as attention consumes each tile. It still builds a host-side `int32` relative-position matrix. At 128 Ki KV positions and a 3,072-token batch, that matrix alone is about **1.5 GiB** for full attention. Prototype passing compact query positions and KV cell positions and deriving the clipped distance in the tiled kernel. Preserve the causal and sliding-window masks, empty cells, attention sinks, and the existing fallback. Test around 1,024-token sliding-window boundaries and after KV growth. This is the first code candidate when long prefill runs out of memory with room left for persistent KV. [Inkling input graph](../src/models/inkling2-loop.cpp) · [Relative-position input](../src/llama-kv-cache.cpp) · [Upstream mask fix](https://github.com/ggml-org/llama.cpp/pull/32429)
2. **Fuse relative-bias lookup into single-token Metal attention if deep decode is attention-bound.** The tiled path currently starts at 20 query tokens. Single-token generation materializes the per-head bias/mask through the fallback. Add an Inkling-specific vector-kernel path that consumes compact positions and the projected bias table. Test 1-token decode, short prefill tails, long full attention, and sliding-window attention against the existing path. This can remove dispatches and temporary traffic while retaining the model’s full-attention work. [Attention graph](../src/llama-graph.cpp) · [Metal Flash Attention dispatch](../ggml/src/ggml-metal/ggml-metal-ops.cpp)
3. **Tune expert scheduling if I/O stalls dominate.** Collect actual router demand by physical block and loop visit. Replay traces offline to compare the existing policy with different per-block allocations at equal memory. Reserve different prompts for validation. On-device, test only the most promising variant. If the trace instead shows reader queue stalls, test `2, 4, 6, 8` reader threads by exposing the existing backend setting through a validated JSON option. The public router currently blocks that setting. Prioritize demand over prefetch when they contend, and keep the required expert IDs, read-before-use ordering, and cache ownership semantics intact. Advance a change on lower wait or higher throughput, even if its hit rate looks similar. [Router allowlist](../tools/server/server-les-router.cpp) · [Expert I/O and scheduling](../src/llama-moe-slot.cpp)
4. **Reduce transient KV growth peaks if they cause the first context failure.** Measure the pause and memory peak at each resize. Prototype a smaller aligned growth step near the measured boundary if it buys usable context. Check the cost of extra copies and graph rebuilds. Keep separate loop-visit state, preserve checkpoint restore, and verify allocation failure leaves valid original buffers. Consider storage-backed KV only as a separate experiment if evidence shows a practical capacity gain at acceptable decode speed. [KV growth implementation](../src/llama-kv-cache.cpp) · [KV growth tests](../tests/test-kv-grow.cpp)

## 5. Verification and acceptance

### Correctness gates

Use deterministic same-GGUF comparisons when tuning the cache and I/O paths. Exercise prefill → decode → prefill, repeated loop visits with separate state, long-context retrieval, cached continuation, cancellation, and restart. For kernel changes, add numerical parity tests against the existing path using relevant shapes and KV types, then run held-out coding and retrieval fixtures. Treat a changed KV format as its own quality experiment. Run the focused native checks for each patch. Changes to shared scheduling, KV, or Metal paths also need real-model regression checks for `qwen4exp` and `qwen35moe`, plus existing synthetic coverage for ordinary GGUF families. Record unavailable model checks explicitly. [Focused build checks](build.md#focused-native-checks) · [Synthetic inference tests](../tests/test-moeshift-inference.py)

### Performance gates

Use these as provisional targets and finalize them once the stock baseline is measured.

- Promote a performance patch when it provides **at least 5% repeatable median decode improvement** at the same occupied depth, or reaches the next context rung with comparable decode. Require the win to exceed run-to-run variation.
- At each candidate context, require the full prompt and fixed-length reply to complete, retrieval checks to pass, and repeated runs under normal laptop use to avoid sustained memory pressure or material swap growth.
- For the everyday profile, use **at least 75% of its own 8 Ki-context decode speed** as an initial long-context floor. Publish first-token latency with that figure, since a setting can generate quickly after a long wait.
- Publish the recommended **Unsloth everyday profile**, a deeper Unsloth profile if the tradeoff warrants it, and a separate IQ1_S profile if it proves useful. Save the benchmark commands and comparison reports. Document any new supported settings and update architecture verification only for cases exercised with real models.

Verification for this plan consisted of repository inspection, hardware checks, and read-only inspection of both cached GGUFs. **Throughput, memory pressure under inference, and the usable context limit remain to be measured.**
