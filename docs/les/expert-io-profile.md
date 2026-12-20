# Qwen4 expert I/O profile

To enable the profile, add `"LLAMA_MOE_MTP_PROFILE": 1` to the Qwen4 model's
existing `env` object in the MoEShift JSON configuration, then restart the
worker. It writes one `[mtp-profile]` JSON record to stderr after each profiled
request. The profile applies to sampled text generation on Qwen4 without image
input. It captures expert activity only while the target model runs
`llama_decode`; prompt evaluation, draft generation and the MTP processing pass
do not submit profile-tagged work. The capture epoch remains open for tagged
Metal completions until the sampler's existing target synchronization point;
the profile adds no synchronization wait. Normal inference is unchanged when
the setting is absent or `0`.

The request object and each `groups` entry include an `expert_io` object. Group
keys are `rows` and `accepted`, matching the existing verification-cycle
groups. The top-level `layers` array contains one entry for each layer with
reported activity:

```json
{
  "expert_io": {
    "requested_experts": 0,
    "cache_hits": 0,
    "cache_misses": 0,
    "read_calls": 0,
    "read_bytes": 0,
    "read_us": 0,
    "metal_gpu_segment_submitted": 0,
    "metal_gpu_segment_count": 0,
    "metal_gpu_segment_us": 0,
    "metal_gpu_gap_count": 0,
    "metal_gpu_gap_us": 0
  },
  "layers": [
    { "layer": 12, "expert_io": {
      "read_calls": 1,
      "read_bytes": 4096,
      "metal_gpu_segment_submitted": 2,
      "metal_gpu_segment_count": 2,
      "metal_gpu_segment_us": 417
    } }
  ]
}
```

The complete numeric counter set is `requested_experts`, `cache_hits`,
`cache_misses`, `recent_hits`, `protected_hits`, `overlap_experts`,
`loaded_experts`, `loaded_bytes`, `install_wall_us`, `read_calls`,
`read_bytes`, `read_us`, `resident_cache_bytes`, `prefetch_reads`,
`prefetch_bytes`, `prefetch_opportunities`, `prefetch_candidates`,
`prefetch_cached`, `prefetch_uncached`, `prefetch_policy_rejected`,
`prefetch_no_slot`, `prefetch_pinned_out`, `prefetch_budget_skipped`,
`prefetch_submitted`, `prefetch_matches`, `prefetch_uncached_matches`,
`staging_submitted`, `staging_hits`, `staging_misses`, `staging_wasted`,
`staging_wait_us`, `staging_copy_us`, `staging_bytes`,
`prefetch_used`, `prefetch_wasted`, `prefetch_waits`, `prefetch_wait_us`,
`prefetch_overlap_us`, `overflow`,
`resident_encode_host_us`, `missing_encode_host_us`, and
`router_map_elapsed_us`. Metal adds `metal_gpu_segment_submitted`,
`metal_gpu_segment_count`, `metal_gpu_segment_us`, `metal_gpu_gap_count`,
`metal_gpu_gap_us`, `slot_mapping_calls`, `slot_mapping_us`, and
`metal_gpu_profile_overflow`, `metal_gpu_timestamp_invalid`, and
`metal_gpu_command_error`. Each of the 18 operation categories
(`router`, `resident`, `missing`, `aggregate`, `attention`, `shared`, `output`,
`other`, `full`, `linear`, `qkv`, `state`, `conv`, `hc`, `norm`, `projection`,
`gate`, and `vocab`) has `metal_op_<category>_us`,
`metal_op_<category>_count`, and `metal_op_<category>_lost` counters. Counters
are additive for the request and its rows/accepted groups; per-layer entries
include the same counters. A counter remains zero when that source does not
report it.

`requested_experts` counts unique experts requested across the layer's rows;
`overlap_experts` counts unique experts routed by at least two rows. Cache hits
and misses classify those unique experts before the layer updates its cache.
`recent_hits` and `protected_hits` split hits by the protected-cache tier.
`loaded_bytes` is packed payload assigned for demand misses. `read_bytes` is the
payload completed through `pread`/`preadv`; it can be served by the OS page
cache, so it is not a physical SSD byte count. `resident_cache_bytes` counts
payload copied from file-backed pages that `mincore` confirmed were resident.
It is a resident-page copy measure, separate from `read_bytes`.

`prefetch_reads` and `prefetch_bytes` count completed lookahead reads, including
resident-page copies. `prefetch_used` counts same-cycle predicted entries later
requested by a route. `prefetch_wasted` counts same-cycle entries displaced
before use and completed duplicate reads discarded after a demand load wins.
Late completions are dropped by their capture-cycle token, so these counters do
not compare reads in one cycle with uses in another. `prefetch_waits` and
`prefetch_wait_us` measure time the decode mapper spent waiting on the existing
per-layer mutex while a same-cycle prefetch publication was pending; they do
not measure time waiting for disk I/O. `install_wall_us` records wall time for
the demand install batch. `prefetch_overlap_us` is the elapsed window from
submitting/arming a prediction to reaching that layer's mapper, a potential
overlap proxy rather than measured SSD or GPU overlap.

The prediction-decision counters account for each actual prediction batch.
`prefetch_opportunities` counts batches, and `prefetch_candidates` counts their
ranked candidates. Candidates split into `prefetch_cached` and
`prefetch_uncached`. Each uncached candidate has one outcome:
`prefetch_policy_rejected`, `prefetch_no_slot`, `prefetch_budget_skipped`, or
`prefetch_submitted`. Thus `prefetch_candidates` equals cached plus uncached,
and `prefetch_uncached` equals the sum of those four outcomes.
`prefetch_pinned_out` is a subset of `prefetch_no_slot`: it counts candidates
that could not get a slot because all recent candidate slots were occupied by
pinned experts. It is included in `prefetch_no_slot`, not an additional outcome.
`prefetch_matches` counts ranked candidates that match actual next-layer demand
from any row in the same verification cycle; `prefetch_uncached_matches` is the
subset that were uncached. These match counters use the same cycle boundary as
the other prediction counters.

`staging_submitted` counts expert payloads submitted to verification staging.
`staging_hits` counts target demand served from that staging, while
`staging_misses` counts staged-mode demand misses that were not served by a
staged payload. `staging_wasted` counts staged payloads unused by demand.
`staging_wait_us` measures time spent waiting for staged payloads, and
`staging_copy_us` measures CPU time copying payloads from staging buffers into
regular demand slots. The staging buffers remain CPU-owned and are never
exposed to the GPU. A staged hit follows the normal demand-slot publication
path; staging does not execute directly from the staging buffer.
`staging_bytes` reports allocated staging payload once per layer per profiled
cycle, rather than once per slot or submission.

`resident_encode_host_us` and `missing_encode_host_us` measure CPU time spent
preparing the corresponding Metal command buffers. `router_map_elapsed_us`
measures host time spent in the router-ID polling loop, including busy polling,
visibility checks and any existing fallback wait. `slot_mapping_us` and
`slot_mapping_calls` measure the existing CPU callback after router IDs are
available; this is separate from router polling.

`metal_gpu_segment_submitted` counts command buffers tagged with the target
decode epoch. `metal_gpu_segment_count` counts tagged buffers that completed
with valid Metal GPU timestamps, and `metal_gpu_segment_us` sums their GPU
durations. The submitted and measured counts expose timestamp coverage;
`metal_gpu_profile_overflow` reports tagged records dropped because the
bounded Metal retention queue was full. A segment can combine a late expert
range with the following router and resident work. The initial/head segment
includes the graph prefix and first router/resident work; prompt prefill is
outside this generation-only capture. The initial/head segment is counted only
in the request and group totals (it uses layer `-1`), so summed layer counts and
times can be lower than those totals. Later segments are attributed to their
source layer. These are combined Metal segment times, not isolated expert
kernel timings.
`metal_gpu_gap_count` and `metal_gpu_gap_us` cover only the
timestamped gaps between consecutive measured segments in the same epoch; they
are elapsed timestamp gaps, not device-idle time or time attributed solely to
I/O. No gap is inferred across missing or untagged records. The profile does not
report GPU memory use.

With `LLAMA_MOE_METAL_OP_PROFILE=1`, each
`metal_op_<category>_count` counts valid GPU-timestamped segments assigned to
that category, and the matching `metal_op_<category>_us` sums their GPU
durations. The corresponding `metal_op_<category>_lost` counts completed
segments assigned to the category whose GPU timestamps were invalid; they have
no duration and are excluded from the valid segment totals. Across categories,
valid counts and durations add up to `metal_gpu_segment_count` and
`metal_gpu_segment_us`. With category profiling disabled, all category counters
are zero. With it enabled, a zero count means the category is unavailable for
the sample; some operations may not have separate segments.

`metal_gpu_timestamp_invalid` and `metal_gpu_command_error` report completed
Metal command buffers with invalid GPU timestamps and command-buffer errors.
These two counters are collected whenever the expert-I/O capture is active,
including when detailed operation-category profiling is disabled. They are
totals across the request and are also reported by layer when the command buffer
has a layer.

These are graph-range groups, not isolated kernel timings. `router` is the
`kernel_qwen4_publish` command buffer and excludes router-logit projection.
`resident` and `missing` cover the first-to-last GPU matrix-multiply range
tagged for each expert phase. `aggregate` covers MoE merge, reduction,
weighting, and output through the exact FFN output boundary; it may include
unavoidable elementwise work. The live Qwen4 shared-expert branch interleaves
the resident range, so it has no separate `shared` timing there; its work is
included in the resident or remainder groups. `shared` is reported only if safe
graph markers define a non-overlapping range.

Within the post-FFN tail, `linear` covers the broad linear-attention path from
`linear_attn_qkv_mixed` through `linear_attn_out`, and `full` covers the full
attention path from `Qcur_full` through `attn_output`. Named subspans are
removed from those broad ranges so every segment belongs to one category.
`qkv` marks the Q/K/V projection, including its fused linear-attention gate and
the recognized full-attention Q/K/V work. `conv` marks the convolution output;
`state` marks recurrent state-cache operations and the state step; `norm` marks
the selected normalization spans; `projection` marks the linear
`ssm_beta_alpha` and `ssm_out` projections plus the recognized `attn_output`
projection; and `hc` marks `l_last` and named hyperconnection mixers. `gate`
marks only the next layer's MoE router-logit projection; it excludes softmax
and selection. `vocab` marks the final `result_output` matrix multiply.

The broad `attention` bucket is the residual post-FFN tail through the next map;
unrecognized work there, including PLE, stays in `attention`. `output` is the
residual final suffix around the vocabulary projection; identified
hyperconnection work stays in `hc`. Other unrecognized nodes outside those
tails stay in `other`. Tail work for the next layer is attributed to the layer
of the preceding map. The initial graph prefix and head work outside these
exact boundaries are reported as `other`.

Capture epochs are bounded to a verification cycle. Collection of new
synchronous events closes after target `llama_decode`, while records from that
decode's saved epoch token remain accepted through the existing sampler
synchronization point. If the target batch has multiple decode chunks, they
reuse the same epoch, so their counters accumulate. Late events after the epoch
is finalized are ignored and cannot be attributed to the next cycle.

For the local Qwen4 runs and their limits, see
[Qwen4 profiling and cache experiments](qwen4-profiling-experiments.md).

If the layer array would make a log line exceed 128 KiB, the main
`[mtp-profile]` record has `layers: []`, `layers_split: true`, and
`layers_parts: N`. Its layer entries follow in `N` `[mtp-profile-layers]`
records; `layers_part` is numbered from 1 through `N`. Join those arrays by
`task_id` to reconstruct the request's top-level `layers` array.
