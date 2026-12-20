#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Operation buckets are shared by collection, aggregation, and serialization.
#define GGML_EXPERT_IO_METAL_OP_CATEGORIES(X) \
    X(router) \
    X(resident) \
    X(missing) \
    X(aggregate) \
    X(attention) \
    X(shared) \
    X(output) \
    X(other) \
    X(full) \
    X(linear) \
    X(qkv) \
    X(state) \
    X(conv) \
    X(hc) \
    X(norm) \
    X(projection) \
    X(gate) \
    X(vocab)

// Bounded counters collected only while an expert-I/O profile cycle is active.
// All fields are additive deltas; units follow the field names.
typedef struct ggml_expert_io_metrics {
    uint64_t requested_experts;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t recent_hits;
    uint64_t protected_hits;
    uint64_t overlap_experts;
    uint64_t loaded_experts;
    uint64_t loaded_bytes;
    uint64_t install_wall_us;
    uint64_t read_calls;
    uint64_t read_bytes;
    uint64_t read_us;
    uint64_t resident_cache_bytes;
    uint64_t prefetch_reads;
    uint64_t prefetch_bytes;
    // Prediction decisions per cycle: one opportunity per prediction batch.
    // Candidate and uncached outcome fields form exclusive partitions;
    // prefetch_pinned_out is a subset of prefetch_no_slot.
    uint64_t prefetch_opportunities;
    uint64_t prefetch_candidates;
    uint64_t prefetch_cached;
    uint64_t prefetch_uncached;
    uint64_t prefetch_policy_rejected;
    uint64_t prefetch_no_slot;
    uint64_t prefetch_pinned_out;
    uint64_t prefetch_budget_skipped;
    uint64_t prefetch_submitted;
    uint64_t prefetch_matches;
    uint64_t prefetch_uncached_matches;
    uint64_t staging_submitted;
    uint64_t staging_hits;
    uint64_t staging_misses;
    uint64_t staging_wasted;
    uint64_t staging_wait_us;
    uint64_t staging_copy_us;
    uint64_t staging_bytes;
    uint64_t prefetch_used;
    uint64_t prefetch_wasted;
    uint64_t prefetch_waits;
    uint64_t prefetch_wait_us;
    uint64_t prefetch_overlap_us;
    uint64_t overflow;
    uint64_t resident_encode_us;
    uint64_t missing_encode_us;
    uint64_t router_wait_us;
    uint64_t metal_gpu_segment_submitted;
    uint64_t metal_gpu_segment_us;
    uint64_t metal_gpu_segment_count;
    // Mutually exclusive operation groups for timestamped Metal segments.
    // *_lost counts completed category segments without valid GPU timestamps.
#define GGML_EXPERT_IO_DECLARE_METAL_OP(category) \
    uint64_t metal_op_##category##_us; \
    uint64_t metal_op_##category##_count; \
    uint64_t metal_op_##category##_lost;
    GGML_EXPERT_IO_METAL_OP_CATEGORIES(GGML_EXPERT_IO_DECLARE_METAL_OP)
#undef GGML_EXPERT_IO_DECLARE_METAL_OP
    // Device timestamp and command-buffer failures are collected even when
    // detailed operation-category profiling is disabled.
    uint64_t metal_gpu_timestamp_invalid;
    uint64_t metal_gpu_command_error;
    uint64_t metal_gpu_gap_us;
    uint64_t metal_gpu_gap_count;
    uint64_t slot_mapping_us;
    uint64_t slot_mapping_calls;
    uint64_t metal_gpu_profile_overflow;
} ggml_expert_io_metrics;

#define GGML_EXPERT_IO_MAX_LAYERS 512

typedef struct ggml_expert_io_layer_metrics {
    int32_t layer;
    ggml_expert_io_metrics metrics;
} ggml_expert_io_layer_metrics;

typedef struct ggml_expert_io_snapshot {
    ggml_expert_io_metrics metrics;
    uint32_t layer_count;
    ggml_expert_io_layer_metrics layers[GGML_EXPERT_IO_MAX_LAYERS];
} ggml_expert_io_snapshot;

// Starts a fresh capture epoch. Calls are process-global and intended for
// MoEShift's single inference slot. Synchronous instrumentation is accepted
// only while active; async jobs should save the returned cycle token when
// submitted and use record_for_cycle() when reporting completion. Closing an
// epoch stops new submissions but preserves tagged completion records until
// end_cycle() or reset().
GGML_API int      ggml_expert_io_profile_is_active(void);
GGML_API uint64_t ggml_expert_io_profile_begin_cycle(void);
GGML_API uint64_t ggml_expert_io_profile_current_cycle(void);
// Closes/reopens synchronous collection for an existing epoch. Tagged async
// completions remain recordable after close_cycle() until end_cycle().
GGML_API void     ggml_expert_io_profile_close_cycle(void);
GGML_API int      ggml_expert_io_profile_resume_cycle(uint64_t cycle);
GGML_API void     ggml_expert_io_profile_record(int32_t layer, const ggml_expert_io_metrics * delta);
GGML_API void     ggml_expert_io_profile_record_for_cycle(uint64_t cycle, int32_t layer,
                                                            const ggml_expert_io_metrics * delta);
GGML_API void ggml_expert_io_profile_end_cycle(ggml_expert_io_snapshot * out);
GGML_API void ggml_expert_io_profile_reset(void);

#ifdef __cplusplus
}
#endif
