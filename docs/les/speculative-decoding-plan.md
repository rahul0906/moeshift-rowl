# Speculative decoding with SSD-streamed MoE experts on an 18 GiB M3 Pro

Proposed for the current `main` working tree, inspected 2 December 2026 at base commit `4f8891ed647a`, including its local LES changes. The first deliverable is an ordinary request to the localhost MoEShift server that uses an 8–10 GB Inkling target, reads prepared experts from SSD, accepts multiple output tokens in one target pass, and returns the same greedy token IDs as serial decoding.

**Start with prompt lookup on Inkling 2 Mini UD-Q2_K_XL.** A repeated passage in a code-editing request supplies draft tokens at almost no memory cost. This lets us answer the expensive engineering question first. Can Metal verify two or three positions, using one bounded set of expert reads per layer, cheaply enough to beat consecutive decode steps? A trained drafter becomes useful once that answer is known.

The current project rules explicitly exclude speculative decoding. The implementation would need a narrow scope change covering opt-in speculation in the existing SSD-backed, single-slot server. Record that decision in the project guidance and architecture documentation when adopting the feature. All milestones use the existing server and dependencies. [Project guidance](../../AGENTS.md) · [Current architecture](../architecture.md)

## Model and memory budget

The laptop reports an Apple M3 Pro and 19,327,352,832 bytes of unified memory (18 GiB). The figures below use **decimal GB for files**. I inspected the two public GGUF headers at Unsloth revision `8078d149286eec7193795413b9e0643da6d11fa1`. Both declare `inkling2_loop`, 128 experts and 8 selected experts. Summing the 48 routed weight tensors by shape and GGML type gives the packed payload expected from the branch's extractor. These figures exclude small manifests, filesystem overhead and working memory. [Unsloth's model files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) · [Expert extractor](../../tools/moe/experts.py)

| Target quant | Original GGUF | Additional packed experts | SSD for both | Decode-window weight payload at the stock 21 slots per visit |
|---|---:|---:|---:|---:|
| [Inkling UD-Q2_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-UD-Q2_K_XL.gguf) | 9.139 GB | 7.888 GB | **17.027 GB** | 2.681 GB |
| [Inkling UD-IQ2_XXS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-UD-IQ2_XXS.gguf) | 8.486 GB | 7.251 GB | **15.738 GB** | 2.416 GB |

The window estimate weights each physical block by its packed bytes per expert. The 12 middle blocks share a window across three visits, while the 12 outer blocks each have one visit. The calculation assumes the shipped unified, protected-window layout. Compare it to the runtime's allocation report. Add resident weights and scales, KV, convolution history, graph scratch, checkpoints, prefill staging and any draft context to obtain the working set. Multiple quant types occur within each file, including `Q2_0` and `NVFP4`. Exercise every actual type in multi-row indexed matmul. [Inkling model architecture](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [Decode-cache layout](protected-decode-cache.md) · [GGML quantization table](../../gguf-py/gguf/constants.py)

Start with one quant. The data volume showed about 32 GiB free during planning. Both prepared targets together would consume about 30.5 GiB before scratch space. For the first run, use a 4,096-token context, 256-token prefill microbatches, the preset's Q8 KV and 128-slot prefill bank, and a zero-slot shared decode bank. Qualify 8,192 context separately. Use an initial **11 GiB combined router and worker physical-footprint budget**, with normal memory pressure and no sustained swap growth on a quiet Mac. These are proposed laptop test limits. The working tree records roughly 4.7–4.9 tok/s for some historical short-prompt runs of the larger Q4 target on battery. Establish a fresh AC baseline on the chosen quant before setting throughput expectations. [Inkling preset](../../configs/inkling-2-mini.json) · [Local measurement notes](THEORY.md)

## What main already implements

| Area | Existing behavior and implementation consequence |
|---|---|
| Public configuration | The public router and worker share an option allowlist. The worker parses arguments and then executes `params.speculative = {}`. Both must change for a JSON profile to reach inference. `n_parallel = 1` already gives the required request model. [Router options](../../tools/server/server-les-router.h) · [Validation and worker launch](../../tools/server/server-les-router.cpp) · [Worker startup](../../tools/server/server-les.cpp) |
| Draft and verification | The worker already batches the last sampled token and the proposals, requests each logit row, checks the draft against the target sampler, handles checkpoints and streams accepted tokens. Reuse this loop and its logits indexing. [Server context](../../tools/server/server-context.cpp) · [Target sampler](../../common/sampling.cpp) · [Draft implementations](../../common/speculative.cpp) |
| Expert storage | `window_max_rows` is a compile-time **1**. Today a multi-row verification pass selects the shared prefill bank. Moving between that bank and single-token decode can drain readers and reset window mappings. The resident/missing Metal path also checks `n_tokens == 1`. Removing the worker reset alone would leave all of this behavior in place. [Context and graph selection](../../src/llama-context.cpp) · [Slot runtime](../../src/llama-moe-slot.cpp) · [MoE graph](../../src/llama-graph.cpp) |
| Rollback | Inkling keeps attention KV and short-convolution history per logical visit. Its graph writes the last convolution tail for the whole microbatch. The context clamps requested recurrent rollback slots to zero for Inkling. Qwen3.6's `qwen35moe` architecture supports bounded snapshots. Start Inkling with checkpoint and replay. [Architecture capabilities](../../src/llama-arch.cpp) · [Inkling graph](../../src/models/inkling2-loop.cpp) · [Recurrent memory](../../src/llama-memory-recurrent.cpp) |

## Milestone 1 — establish the target and a correctness oracle

1. Prepare the exact target from the source checkout. Run the extractor's full byte verification. Give each quant its own directory. The larger Q4 pack already used on this machine has different bytes. Start with the standard Inkling JSON profile, point it at the new GGUF and manifest, and apply the short-context settings above. Use the source-built executable for all comparisons. [Build instructions](../build.md) · [Manual setup](../../configs/README.md#manual-setup)

   ```sh
   mkdir -p "$PWD/tmp"
   MODEL_DIR=$(mktemp -d "$PWD/tmp/inkling-q2.XXXXXX")
   EXPERTS="$MODEL_DIR/experts"
   PROFILE="$MODEL_DIR/serial.json"
   hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q2_K_XL.gguf \
     --revision 8078d149286eec7193795413b9e0643da6d11fa1 --local-dir "$MODEL_DIR"
   MODEL="$MODEL_DIR/Inkling-2-Mini-UD-Q2_K_XL.gguf"
   .venv/bin/python tools/moe/experts.py extract --model "$MODEL" --out-dir "$EXPERTS"
   .venv/bin/python tools/moe/experts.py verify --model "$MODEL" --experts "$EXPERTS"
   .venv/bin/python - "$PROFILE" "$MODEL" "$EXPERTS" <<'PY'
   import json
   import sys
   from pathlib import Path

   output, model, experts = map(Path, sys.argv[1:])
   config = json.loads(Path("configs/inkling-2-mini.json").read_text())
   profile = config["models"]["inkling-2-mini"]
   profile["args"].update({
       "model": str(model), "moe-experts": str(experts),
       "ctx-size": 4096, "prefill-max-tokens": 256,
   })
   profile["env"].update({"LLAMA_MOE_SUMMARY": 1, "LLAMA_MOE_QUIET": 1})
   with output.open("x") as handle:
       handle.write(json.dumps(config, indent=2) + "\n")
   PY
   build/bin/moeshift --config "$PROFILE"
   ```

   Keep the resulting `serial.json` and pack for every comparison. Capture target token IDs, target logits at selected positions, startup, first-token latency, decode time and memory. Use a diagnostic run with nonzero expert misses/reads and correlate it with physical disk reads.

2. Build a test-only proposer that can replay known serial continuations, substitute a wrong ID at a chosen position, or propose nothing. Drive the real SSD target with these inputs and expose emitted IDs to the test harness. A perfect proposal measures the verifier's best case on that trace. Forced errors measure the cost and correctness of recovering at each position. Production requests never receive future tokens from this fixture.
3. On small fixtures, compare ordinary same-quant inference with serial SSD inference once to detect packing, scale or Metal faults. Then compare **serial SSD against speculative SSD on the identical quant** for every feature test. A clean run needs exact greedy IDs, a real multi-row target call and at least one accepted proposal. Measure low-bit model quality separately on representative coding and chat tasks before choosing a daily profile.

## Milestone 2 — connect prompt lookup to the public server

Add only `spec-type` and `spec-draft-n-max` to the model's JSON `args` for the first version. The following is a fragment to merge into the Inkling profile **after implementation**. A missing type or `none` selects serial decoding.

```json
{
  "spec-type": "ngram-simple",
  "spec-draft-n-max": 2
}
```

- Validate a single supported method, a positive bounded integer (initially 1–3), `moe-experts`, and an `inkling2_loop` target for the first profile. Default an explicitly enabled method to one proposal if its cap is omitted. Carry these settings through the router's private worker arguments. Replace the unconditional reset with validated defaults. Keep public tuning in the model JSON, accounting for `apply_overrides`, which currently copies generic flags into every profile. Reject explicit invalid profiles with a specific error and preserve the existing rejection of `--parallel`. [Router](../../tools/server/server-les-router.cpp) · [Router tests](../../tests/test-moeshift-router.py)
- Reuse `ngram-simple`. Search the committed prompt and generated history for the last **four** token IDs and copy the observed continuation. The local helper returns nothing if the available copy is shorter than its lookup key. Set its internal copy limit to at least four, then trim its result to the configured verification budget. Setting its copy length directly to one or two with a four-token key would produce no proposals. A no-match request continues with one regular SSD decode. [Prompt lookup](../../common/ngram-map.cpp) · [Common draft cap](../../common/speculative.cpp)
- Apply the cap at the server's draft boundary for every proposer. Bound it by the JSON cap, remaining output and context, the actual batch and microbatch capacity minus the anchor row, and the bank chosen for verification. The reference uses the 128-slot shared bank. Milestone 3 substitutes a per-window bound. Skip drafting entirely when the result is zero. The current common truncation runs only for positive caps. Replace the slot-wide `can_speculate()` check with per-request eligibility wherever it controls drafting or disables backend sampling. For the first release, use speculation for greedy text requests. Requests needing stochastic sampling, grammar/tool constraints or token logprobs use normal SSD decoding until qualified. The speculative emission path currently leaves `result.probs` unfinished. [Server request loop](../../tools/server/server-context.cpp)
- Use the existing shared-bank multi-row path as a correctness reference before optimizing the windows. Record its phase transitions and memory peaks. Exercise buffered and SSE forms of both completions endpoints, using the same one-slot worker. The reference meets this milestone when an accepted and a rejected block both yield the serial continuation through the public HTTP API.

For a first HTTP smoke test, send this request once against the serial profile and again after restarting with the opt-in profile. The repeated text gives the lookup a chance to propose tokens. Check actual proposals, accepted prefix and verify-row counters alongside the reply.

```sh
curl -sS http://127.0.0.1:8080/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","prompt":"Repeat this line twice exactly.\nThe record contains a date, a name and a checksum.\n","temperature":0,"seed":17,"max_tokens":64,"cache_prompt":false,"stream":false}'
```

### Commit and rollback contract

For a prefix whose last emitted token is still to be evaluated (the **anchor**), a proposal of `K` tokens needs **`K + 1` causal target rows**. Row zero predicts proposal one. After each match, continue to the next target row. At the first mismatch, emit the target's sampled token and discard the rest of the proposal. If all match, emit the target's bonus token from the last row. A nonterminal round therefore emits `1 + accepted_prefix_length` new tokens. The correction or bonus becomes the next anchor. This matches the indexing in the branch's sampler. [Verification implementation](../../common/sampling.cpp)

Before verification, retain the committed position, target checkpoint or rollback handle, sampler state and any draft state. On rejection, truncate KV and restore recurrent state to the same logical prefix. Start Inkling with the existing checkpoint/restore primitives and replay the anchor plus accepted inputs as needed. Test the sliding-window wrap boundary, where an append could overwrite older KV. If truncation cannot recover that state, restore a sufficient snapshot or rebuild from the committed prefix. A proposed faster Inkling rollback must save every affected convolution channel at each logical visit for each rollback position before enabling the architecture flag. Track checkpoint bytes and replay time from day one.

Publish only confirmed output. If a stop string, EOS, token limit or disconnect lands inside a verified block, stop at the public boundary. Keep the prompt cache, token history, sampler/grammar state, generated-token counts and draft cursor consistent with the reusable prefix, or invalidate that request's reusable state. Undo partial mutations before any retry. Count each emitted token once even when target work is replayed.

## Milestone 3 — keep verification in bounded decode windows

**Carry the purpose of a target call explicitly.** Mark a verification call in the server, propagate it through target `llama_decode` and each internal microbatch, and reset it on every exit. Preserve the automatic phase choice for callers that supply no intent. Resolve the physical bank once and use that decision for the graph's tensor views, graph reuse key, slot writes, prefill staging, I/O waits and counters. An equally short prompt tail must retain its normal path. Single-token generation followed by a two-row verification should keep the warm decode mappings. [Graph reuse](../../src/llama-graph.h) · [Context](../../src/llama-context.cpp) · [Slot allocator](../../src/llama-moe-slot.cpp)

**Budget the union of routed experts.** Each Inkling row can select eight experts per layer visit. With the anchor included, one proposed token can require 16 distinct experts, two can require 24, and three can require 32. The stock nonlooped window has 21 total slots, including a recent group of 15. The current protected-cache miss policy can exhaust eligible recent victims while protected slots still exist. The looped blocks' larger windows cannot compensate for a narrow outer block. [Protected-cache implementation](../../src/llama-moe-protected-cache.h) · [Inkling preset](../../configs/inkling-2-mini.json)

| Proposed capacity experiment | Recent / protected slots per visit | Consequence for Q2_K_XL |
|---|---|---|
| One proposal, two rows | 16 / 5, using decode width 13 and prefetch depth 3 | Same 21-slot, 2.681 GB weight budget as stock. Can cover 16 demand IDs after competing reads drain. |
| Two proposals, three rows | 24 / 1, using decode width 21 and depth 3 | 25 total slots. Estimated window payload **3.191 GB**, an increase of **0.511 GB** over stock. |
| Three proposals, four rows | Require 32 demand-usable slots per visit or a tested split | Try only if the two-proposal result earns its memory and wider routing remains economical. |

1. Before dispatch, compute a conservative row cap from the **smallest guaranteed demand capacity** across active physical windows and each visit's top-k. Account for protected policy, reserved prefetch space, pending ownership and loop sharing. For the first verifier, drain conflicting prefetch work and suppress new competing lookahead reads during verification. Budget for disjoint expert IDs. If the bound fails, shorten the block before mutating model state, down to serial decode if necessary. If an unexpected capacity failure occurs mid-graph, drain the work, restore the last committed checkpoint and retry once through the serial path.
2. For each layer visit, reuse the existing slot map to deduplicate the real router's expert IDs over all rows. Pin the union, read each missing packed span once, then map IDs back to the original row and top-k order. Keep the quant-specific scales indexed by original expert ID. A physical owner's slots and ticket must stay valid through all dependent Metal work, including subsequent Inkling visits. Demand-read failure must fail the request or recover from a known checkpoint. Substituting an expert changes the model.
3. Use ordinary multi-row indexed multiplication with the `ALL` phase first. Publish positive slot IDs and guarantee readiness before the first consuming kernel. Reuse the registered demand ticket and Metal wait, or synchronously finish the install for the reference implementation. Keep the guarded single-row resident/missing kernels for ordinary decode. Profile before extending that split to multiple rows. Force a delayed read and disjoint routing in tests so an early consumer cannot pass by luck. [Metal wait](../../ggml/src/ggml-metal/ggml-metal-context.m) · [Phase tests](../../tests/test-metal-moe-phases.cpp)
4. Separate physical caching from committed demand history. Reads for rejected suffixes can leave correctly identified weights resident. Count their cost. Stage per-row demand votes and advance protected-cache frequency for retained target inputs in order, exactly once across checkpoint replay. Clear pending ownership or wait for its epoch before eviction, cancellation, park or switching phase. Check that zero, partial and full acceptance leave the next serial step correct.

## Milestone 4 — measure the crossover on this laptop

Let `T1` be seconds per emitted token for serial SSD decode on the same workload. Measure total wall time across speculative rounds, including lookup, verification, checkpoint/restore, fallback and replay. For fixed-length nonterminal rounds, the break-even test is

```text
speedup = T1 × sum(tokens actually emitted) / sum(round wall seconds)
break-even mean emitted tokens per round = mean round wall seconds / T1
```

For example, if three-row verification plus its overhead costs 1.6 serial steps, it needs **more than 0.6 accepted proposals per round** just to break even. Wider blocks can fetch more unique experts, and rejected rows still consume I/O. Run the perfect-proposal fixture first. If even perfect proposals lose at a given width, work on target verification or narrow the block before investing in a better drafter. MoESD motivates measuring target efficiency separately from acceptance. SpecMoEOff motivates grouping work per transferred expert. Their results use different hardware and memory paths. [MoESD](https://papers.nips.cc/paper_files/paper/2025/hash/b637af7745d3ad4cb0b9cdaa056ab41e-Abstract-Conference.html) · [SpecMoEOff](https://arxiv.org/abs/2508.21706)

| Experiment | Comparison | Decision |
|---|---|---|
| Target cost | Same serial token trace, then forced correct blocks of 2, 3 and 4 rows where capacity permits. Also force rejection at each position. | Record target ms, distinct experts per visit, miss bytes and replay cost. Select the smallest width with measurable headroom. |
| Real prompts | SSD serial, prompt lookup on the reference bank, then lookup on decode windows. Use code edits with repeated spans, extraction, natural chat and original prose. | Report each workload, including rounds with no proposal. Only a held-out gain counts toward shipping. |
| Cache and disk | Compare A/B at identical slot budgets. Then compare the complete candidate profile with the stock serial profile. Run worker-cold and deliberately warm cases separately. | Record bytes requested by the loader, device-read bytes above idle background from `iostat`, hit and prefetch counts, phase switches and window size. A worker restart can leave macOS's file cache warm. Identify trials with physical reads during decode before attributing a gain to SSD activity. |
| Context and memory | 256- and 2,048-token prompts at 4K context, then roughly 6K input at 8K context. Run 128 and 512 output tokens where they fit, followed by repeated turns. | Record peak physical footprint across prefill, verification and restore, memory pressure, swap delta, first-token latency and p95 time between streamed emissions. |

Extend the existing request summary with attempted rounds, actual proposals, accepted prefixes by position, emitted tokens, verify rows, phase transitions, checkpoint/replay time, maximum expert union and demand/prefetch bytes per emitted token. Distinguish prompt, serial decode, verify and replay even when two use the same physical bank. Count every actual target forward and count each logical acceptance once. Report target-only fallback reasons. Use wall time for speedup since GPU and reader timings overlap. [Instrumentation](instrumentation.md) · [Community benchmark runner](../../benchmarks/run.py)

Use AC power, the same build, prompts, sampler, KV types, cache policy and output budget. Disable prompt caching for speed comparisons and test prompt-cache reuse separately. Run one warmup, then at least six paired measurements per workload, interleaving serial–candidate–serial. Report medians and a paired 95% interval on the speed ratio, plus completion wall time and first-token latency. Use the existing benchmark payloads for comparability and a separate speculative panel with token IDs and streaming timestamps. The community runner currently records three runs and summary timings.

**Proposed release gates.** Functional success requires matching greedy IDs on the agreed panel, zero leaked draft tokens, correct continuation after rejection/cancellation, evidence of SSD expert reads, and a real accepted multi-row block. For a recommended coding profile, require at least **15% higher median emitted tok/s** on held-out code edits, a paired interval above 1.0, at most 5% ordinary-chat throughput regression with fallback, at most 10% first-token latency regression, and the 11 GiB memory budget. Recheck the feature-off path on ordinary GGUF and all three current LES architectures. A functional opt-in prototype and a recommended performance profile are separate milestones.

## Follow-on experiments

For learned proposals, extend JSON validation with a local `spec-draft-model` path required by those methods. Resolve it relative to the configuration directory in both validation and worker launch. Check the target/draft architecture pair, vocabulary, required tensors and shapes before serving. Return a load error for an explicitly incompatible pair. Warm and resynchronize draft state after prompt-cache reuse, truncation or a sequence of target-only requests. [Worker launch](../../tools/server/server-les-router.cpp) · [Draft initialization](../../tools/server/server-context.cpp)

- **A learned Inkling draft for free-form generation.** A 1,002,144,928-byte BF16 Inkling DFlash2 GGUF is already present locally. Its metadata declares block size 8, target layers `[4, 10, 16, 24]` and target visits `[5, 23, 41, 48]`. It carries selector tensors and two-tap attention/FFN convolutions. Main recognizes `draft-dflash` and `draft-dspark`. Its DFlash graph and target feature extraction do not implement that DFlash2 contract. Add metadata-based variant validation, convolution and candidate-path selection, explicit visit/output taps with checked indexing, and independent draft KV/feature rollback. Verify intermediate features and selected tokens against the authors' reference on fixed inputs. Reuse the server's target embedding/head attachment and clearing of expert paths for a dense draft. Keep the drafter resident and cap verified proposals to the measured width even if the draft computes all eight positions. IQ2_XXS plus this drafter totals **9.49 GB of GGUF files**, before packs and working memory. [Drafter specification](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) · [Branch DFlash loader](../../src/models/dflash.cpp)
- **A second MoE family.** Qwen3.6-35B-A3B `i1-IQ2_XXS` is a 9.498 GB GGUF candidate. Start with prompt lookup and byte-verified experts, then try the resident 0.533 GB Qwen3.5-0.8B Q4_K_M with `draft-simple` if token IDs, control tokens and tokenizer behavior match. Fail initialization on an incompatible pair. Budget target and draft KV independently. Exercise bounded recurrent rollback with correctly allocated snapshots. The current common parameter helper requests snapshots for some neural methods and omits prompt lookup and `draft-simple`. Only enable that optimization after checking its footprint and replay parity. Qwen's appended MTP block would need a separate weight and expert-residency check. Keep the 125B Flash Next preset as a feature-off regression case. [Qwen target file](https://huggingface.co/mradermacher/Qwen3.6-35B-A3B-i1-GGUF/blob/main/Qwen3.6-35B-A3B.i1-IQ2_XXS.gguf) · [Small Qwen draft](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/main/Qwen3.5-0.8B-Q4_K_M.gguf) · [Snapshot selection](../../common/common.h)
- **Adaptive width and prefetch.** After fixed-width results, estimate recent wall milliseconds per committed token for widths 0, 1 and 2. Back off when acceptance falls, expert unions grow or I/O waits dominate. Periodically probe a wider block so chat can recover when the user pastes code. Test prefetch on/off separately, with a byte budget and demand priority. A draft token or hidden feature can inform prefetch timing. Only the target router selects the experts used for logits. SP-MoE's structural correspondence between models would need to be demonstrated for the chosen pair. [SP-MoE](https://arxiv.org/abs/2510.10302)
- **Stochastic decoding.** The branch already samples the target at each row and retains a proposal while sampled IDs match. That sequential rule can preserve the target distribution provided sampler state advances only on committed tokens. Qualify it first with fixed logits, a controlled RNG, grammar transitions, and multi-seed distribution tests. A later proposer that supplies full proposal probabilities can use acceptance `min(1, p(x)/q(x))` and sample the normalized positive residual `max(p-q, 0)` on rejection. Use the actual post-processor distributions at the same prefix. Target-only history lookup needs no proposal probabilities for the existing target-sampling rule. [Leviathan et al.](https://proceedings.mlr.press/v202/leviathan23a.html) · [Chen et al.](https://arxiv.org/abs/2302.01318)

## Verification before calling a profile supported

| Check | Required evidence |
|---|---|
| Routing and Metal | Repeated, all-disjoint and near-capacity expert IDs across rows. Include a slow or failed read, mixed quant types/scales, nonlooped blocks and repeated physical blocks. Compare per-row outputs and the next-token logits with serial execution. At the first greedy divergence, replay the identical prefix and log the top-two margin, router IDs, slot mapping and quant type to distinguish rounding from a wrong expert or stale state. |
| Rollback and API | Force rejection at every position and full acceptance. Test no match, one token remaining, EOS or a stop string inside a block, logprobs/grammar fallback, warm prompt reuse, client disconnect, worker switch and verification at a context or sliding-window boundary. Check the next request and compare continuation after teacher-forcing the same committed prefix. |
| Shared-code regressions | Extend the router, protected-cache, Metal MoE phase and active-range tests. Run ordinary GGUF inference checks, KV growth/state compatibility and recurrent rollback tests. The recurrent test can skip when rollback slots are disabled. Require an exercised Inkling checkpoint test and an exercised Qwen snapshot test for the relevant capability. Record synthetic and real-model coverage separately. [Build and test commands](../build.md) · [Recurrent test](../../tests/test-recurrent-state-rollback.cpp) |
| Publication | Record the source revision and working-tree changes, GGUF revision/hash, manifest, effective JSON, workload and AC/memory conditions. Document the approved settings and their limitations in the configuration reference and update the architecture support table only for model/quant/feature combinations actually exercised. [Configuration reference](../../configs/README.md) · [Supported architectures](../supported-architectures.md) |
