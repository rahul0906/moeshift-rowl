#include "ggml-impl.h"
#include "ggml-expert-profile.h"

#include <array>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <mutex>

static std::terminate_handler previous_terminate_handler;

GGML_NORETURN static void ggml_uncaught_exception() {
    ggml_print_backtrace();
    if (previous_terminate_handler) {
        previous_terminate_handler();
    }
    abort(); // unreachable unless previous_terminate_handler was nullptr
}

static bool ggml_uncaught_exception_init = []{
    const char * GGML_NO_BACKTRACE = getenv("GGML_NO_BACKTRACE");
    if (GGML_NO_BACKTRACE) {
        return false;
    }
    const auto prev{std::get_terminate()};
    GGML_ASSERT(prev != ggml_uncaught_exception);
    previous_terminate_handler = prev;
    std::set_terminate(ggml_uncaught_exception);
    return true;
}();

namespace {

struct ggml_expert_io_profile_state {
    std::atomic<bool> active { false };
    std::atomic<bool> open { false };
    std::atomic<uint64_t> cycle { 0 };
    std::mutex mutex;
    ggml_expert_io_metrics metrics {};
    std::array<ggml_expert_io_metrics, GGML_EXPERT_IO_MAX_LAYERS> layers {};
    std::array<bool, GGML_EXPERT_IO_MAX_LAYERS> layer_present {};
    std::array<int32_t, GGML_EXPERT_IO_MAX_LAYERS> touched_layers {};
    uint32_t touched_count = 0;
};

ggml_expert_io_profile_state & ggml_expert_io_profile_get_state() {
    static ggml_expert_io_profile_state state;
    return state;
}

uint64_t ggml_expert_io_add_saturated(uint64_t left, uint64_t right) {
    return UINT64_MAX - left < right ? UINT64_MAX : left + right;
}

void ggml_expert_io_add(ggml_expert_io_metrics & dst, const ggml_expert_io_metrics & src) {
#define GGML_EXPERT_IO_ADD(field) dst.field = ggml_expert_io_add_saturated(dst.field, src.field)
    GGML_EXPERT_IO_ADD(requested_experts);
    GGML_EXPERT_IO_ADD(cache_hits);
    GGML_EXPERT_IO_ADD(cache_misses);
    GGML_EXPERT_IO_ADD(recent_hits);
    GGML_EXPERT_IO_ADD(protected_hits);
    GGML_EXPERT_IO_ADD(overlap_experts);
    GGML_EXPERT_IO_ADD(loaded_experts);
    GGML_EXPERT_IO_ADD(loaded_bytes);
    GGML_EXPERT_IO_ADD(install_wall_us);
    GGML_EXPERT_IO_ADD(read_calls);
    GGML_EXPERT_IO_ADD(read_bytes);
    GGML_EXPERT_IO_ADD(read_us);
    GGML_EXPERT_IO_ADD(resident_cache_bytes);
    GGML_EXPERT_IO_ADD(prefetch_reads);
    GGML_EXPERT_IO_ADD(prefetch_bytes);
    GGML_EXPERT_IO_ADD(prefetch_opportunities);
    GGML_EXPERT_IO_ADD(prefetch_candidates);
    GGML_EXPERT_IO_ADD(prefetch_cached);
    GGML_EXPERT_IO_ADD(prefetch_uncached);
    GGML_EXPERT_IO_ADD(prefetch_policy_rejected);
    GGML_EXPERT_IO_ADD(prefetch_no_slot);
    GGML_EXPERT_IO_ADD(prefetch_pinned_out);
    GGML_EXPERT_IO_ADD(prefetch_budget_skipped);
    GGML_EXPERT_IO_ADD(prefetch_submitted);
    GGML_EXPERT_IO_ADD(prefetch_matches);
    GGML_EXPERT_IO_ADD(prefetch_uncached_matches);
    GGML_EXPERT_IO_ADD(staging_submitted);
    GGML_EXPERT_IO_ADD(staging_hits);
    GGML_EXPERT_IO_ADD(staging_misses);
    GGML_EXPERT_IO_ADD(staging_wasted);
    GGML_EXPERT_IO_ADD(staging_wait_us);
    GGML_EXPERT_IO_ADD(staging_copy_us);
    GGML_EXPERT_IO_ADD(staging_bytes);
    GGML_EXPERT_IO_ADD(prefetch_used);
    GGML_EXPERT_IO_ADD(prefetch_wasted);
    GGML_EXPERT_IO_ADD(prefetch_waits);
    GGML_EXPERT_IO_ADD(prefetch_wait_us);
    GGML_EXPERT_IO_ADD(prefetch_overlap_us);
    GGML_EXPERT_IO_ADD(overflow);
    GGML_EXPERT_IO_ADD(resident_encode_us);
    GGML_EXPERT_IO_ADD(missing_encode_us);
    GGML_EXPERT_IO_ADD(router_wait_us);
    GGML_EXPERT_IO_ADD(metal_gpu_segment_submitted);
    GGML_EXPERT_IO_ADD(metal_gpu_segment_us);
    GGML_EXPERT_IO_ADD(metal_gpu_segment_count);
#define GGML_EXPERT_IO_ADD_METAL_OP(category) \
    GGML_EXPERT_IO_ADD(metal_op_##category##_us); \
    GGML_EXPERT_IO_ADD(metal_op_##category##_count); \
    GGML_EXPERT_IO_ADD(metal_op_##category##_lost);
    GGML_EXPERT_IO_METAL_OP_CATEGORIES(GGML_EXPERT_IO_ADD_METAL_OP)
#undef GGML_EXPERT_IO_ADD_METAL_OP
    GGML_EXPERT_IO_ADD(metal_gpu_timestamp_invalid);
    GGML_EXPERT_IO_ADD(metal_gpu_command_error);
    GGML_EXPERT_IO_ADD(metal_gpu_gap_us);
    GGML_EXPERT_IO_ADD(metal_gpu_gap_count);
    GGML_EXPERT_IO_ADD(slot_mapping_us);
    GGML_EXPERT_IO_ADD(slot_mapping_calls);
    GGML_EXPERT_IO_ADD(metal_gpu_profile_overflow);
#undef GGML_EXPERT_IO_ADD
}

void ggml_expert_io_clear(ggml_expert_io_profile_state & state) {
    state.metrics = {};
    for (uint32_t i = 0; i < state.touched_count; ++i) {
        const int32_t layer = state.touched_layers[i];
        state.layers[layer] = {};
        state.layer_present[layer] = false;
    }
    state.touched_count = 0;
}

} // namespace

extern "C" {

int ggml_expert_io_profile_is_active(void) {
    return ggml_expert_io_profile_get_state().active.load(std::memory_order_relaxed);
}

uint64_t ggml_expert_io_profile_begin_cycle(void) {
    auto & state = ggml_expert_io_profile_get_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.open.load(std::memory_order_relaxed)) {
        return 0;
    }
    state.active.store(false, std::memory_order_relaxed);
    ggml_expert_io_clear(state);
    uint64_t cycle = state.cycle.fetch_add(1, std::memory_order_relaxed) + 1;
    if (cycle == 0) {
        cycle = state.cycle.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    state.open.store(true, std::memory_order_release);
    state.active.store(true, std::memory_order_release);
    return cycle;
}

uint64_t ggml_expert_io_profile_current_cycle(void) {
    auto & state = ggml_expert_io_profile_get_state();
    if (!state.active.load(std::memory_order_acquire)) {
        return 0;
    }
    const uint64_t cycle = state.cycle.load(std::memory_order_relaxed);
    return state.active.load(std::memory_order_acquire) ? cycle : 0;
}

void ggml_expert_io_profile_close_cycle(void) {
    ggml_expert_io_profile_get_state().active.store(false, std::memory_order_release);
}

int ggml_expert_io_profile_resume_cycle(uint64_t cycle) {
    auto & state = ggml_expert_io_profile_get_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (cycle == 0 || !state.open.load(std::memory_order_acquire) ||
            state.cycle.load(std::memory_order_relaxed) != cycle) {
        return 0;
    }
    state.active.store(true, std::memory_order_release);
    return 1;
}

void ggml_expert_io_profile_record_for_cycle(uint64_t cycle, int32_t layer,
                                              const ggml_expert_io_metrics * delta) {
    if (delta == nullptr) {
        return;
    }
    auto & state = ggml_expert_io_profile_get_state();
    if (cycle == 0 || !state.open.load(std::memory_order_acquire) ||
            state.cycle.load(std::memory_order_relaxed) != cycle) {
        return;
    }
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.open.load(std::memory_order_relaxed) ||
            state.cycle.load(std::memory_order_relaxed) != cycle) {
        return;
    }
    ggml_expert_io_add(state.metrics, *delta);
    if (layer >= 0 && layer < GGML_EXPERT_IO_MAX_LAYERS) {
        if (!state.layer_present[static_cast<size_t>(layer)]) {
            state.layer_present[static_cast<size_t>(layer)] = true;
            state.touched_layers[state.touched_count++] = layer;
        }
        ggml_expert_io_add(state.layers[static_cast<size_t>(layer)], *delta);
    }
}

void ggml_expert_io_profile_record(int32_t layer, const ggml_expert_io_metrics * delta) {
    ggml_expert_io_profile_record_for_cycle(ggml_expert_io_profile_current_cycle(), layer, delta);
}

void ggml_expert_io_profile_end_cycle(ggml_expert_io_snapshot * out) {
    auto & state = ggml_expert_io_profile_get_state();
    state.active.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(state.mutex);
    state.open.store(false, std::memory_order_release);
    if (out != nullptr) {
        out->metrics = {};
        out->layer_count = 0;
        out->metrics = state.metrics;
        for (size_t layer = 0; layer < state.layer_present.size(); ++layer) {
            if (!state.layer_present[layer]) {
                continue;
            }
            auto & entry = out->layers[out->layer_count++];
            entry.layer = static_cast<int32_t>(layer);
            entry.metrics = state.layers[layer];
        }
    }
    ggml_expert_io_clear(state);
}

void ggml_expert_io_profile_reset(void) {
    auto & state = ggml_expert_io_profile_get_state();
    state.active.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(state.mutex);
    state.open.store(false, std::memory_order_release);
    ggml_expert_io_clear(state);
}

} // extern "C"
