#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "ggml-expert-profile.h"

namespace mtp_profile {

struct phase_times {
    uint64_t draft = 0;
    uint64_t checkpoint = 0;
    uint64_t target_decode = 0;
    uint64_t mtp_process = 0;
    uint64_t sampling = 0;
    uint64_t rollback = 0;
    uint64_t state_commit = 0;
    uint64_t cycle = 0;
};

struct verification_group {
    uint64_t cycles = 0;
    phase_times phase_us;
    ggml_expert_io_metrics expert_io {};
};

class request_metrics {
public:
    void reset() {
        cycles_ = 0;
        drafted_ = 0;
        accepted_ = 0;
        retries_ = 0;
        fallbacks_ = 0;
        phase_us_ = {};
        for (auto & row : groups_) {
            row = {};
        }
        cycle_latency_bins_ = {};
        cycle_latency_samples_ = 0;
        cycle_latency_overflow_max_us_ = 0;
        expert_io_ = {};
        expert_io_layers_ = {};
    }

    void add_drafted(uint64_t count) {
        drafted_ = add_saturated(drafted_, count);
    }

    void add_accepted(uint64_t count) {
        accepted_ = add_saturated(accepted_, count);
    }

    // rows is the number of target verification rows, including the sampled
    // target token. Invalid pairs are ignored so the fixed JSON buckets stay
    // within rows=1..3 and accepted=0..rows-1.
    void record_cycle(uint8_t rows, uint8_t accepted, const phase_times & times,
                      bool retry, bool fallback) {
        if (rows < 1 || rows > 3 || accepted >= rows) {
            return;
        }

        cycles_ = add_saturated(cycles_, 1);
        if (retry) {
            retries_ = add_saturated(retries_, 1);
        }
        if (fallback) {
            fallbacks_ = add_saturated(fallbacks_, 1);
        }

        add_times(phase_us_, times);
        auto & group = groups_[rows - 1][accepted];
        group.cycles = add_saturated(group.cycles, 1);
        add_times(group.phase_us, times);
        add_cycle_latency(times.cycle);

    }

    void record_expert_io(uint8_t rows, uint8_t accepted, const ggml_expert_io_snapshot & snapshot) {
        if (rows < 1 || rows > 3 || accepted >= rows) {
            return;
        }
        add_metrics(expert_io_, snapshot.metrics);
        add_metrics(groups_[rows - 1][accepted].expert_io, snapshot.metrics);
        for (uint32_t i = 0; i < snapshot.layer_count && i < GGML_EXPERT_IO_MAX_LAYERS; ++i) {
            const auto & entry = snapshot.layers[i];
            if (entry.layer < 0 || entry.layer >= GGML_EXPERT_IO_MAX_LAYERS) {
                continue;
            }
            add_metrics(expert_io_layers_[entry.layer], entry.metrics);
        }
    }

    uint64_t cycles() const { return cycles_; }
    uint64_t drafted() const { return drafted_; }
    uint64_t accepted() const { return accepted_; }
    uint64_t retries() const { return retries_; }
    uint64_t fallbacks() const { return fallbacks_; }
    const phase_times & phase_us() const { return phase_us_; }
    const verification_group & group(uint8_t rows, uint8_t accepted) const {
        static const verification_group empty;
        if (rows < 1 || rows > 3 || accepted >= rows) {
            return empty;
        }
        return groups_[rows - 1][accepted];
    }

    std::string to_json_line(int task_id, bool mtp_enabled) const {
        return "[mtp-profile] " + json_record(task_id, mtp_enabled).dump();
    }

    std::vector<std::string> to_json_lines(int task_id, bool mtp_enabled) const {
        using json = nlohmann::ordered_json;
        constexpr size_t max_line_bytes = 128 * 1024;
        constexpr const char * prefix = "[mtp-profile] ";
        constexpr const char * layer_prefix = "[mtp-profile-layers] ";

        auto record = json_record(task_id, mtp_enabled);
        const std::string full_line = std::string(prefix) + record.dump();
        if (full_line.size() <= max_line_bytes) {
            return { full_line };
        }

        const json all_layers = record.at("layers");
        std::vector<json> layer_parts;
        json current = json::array();
        for (const auto & layer : all_layers) {
            json candidate = current;
            candidate.push_back(layer);
            const json continuation = {
                {"task_id", task_id},
                {"layers_part", layer_parts.size() + 1},
                {"layers", candidate},
            };
            if (!current.empty() && std::string(layer_prefix).size() + continuation.dump().size() > max_line_bytes) {
                layer_parts.push_back(std::move(current));
                current = json::array();
                candidate = current;
                candidate.push_back(layer);
            }
            current = std::move(candidate);
        }
        if (!current.empty()) {
            layer_parts.push_back(std::move(current));
        }

        record["layers"] = json::array();
        record["layers_split"] = true;
        record["layers_parts"] = layer_parts.size();
        std::vector<std::string> lines;
        lines.reserve(layer_parts.size() + 1);
        lines.push_back(std::string(prefix) + record.dump());
        for (size_t i = 0; i < layer_parts.size(); ++i) {
            const json continuation = {
                {"task_id", task_id},
                {"layers_part", i + 1},
                {"layers_parts", layer_parts.size()},
                {"layers", std::move(layer_parts[i])},
            };
            lines.push_back(std::string(layer_prefix) + continuation.dump());
        }
        return lines;
    }

private:
    nlohmann::ordered_json json_record(int task_id, bool mtp_enabled) const {
        using json = nlohmann::ordered_json;
        json groups = json::array();
        for (uint8_t rows = 1; rows <= 3; ++rows) {
            for (uint8_t accepted = 0; accepted < rows; ++accepted) {
                const auto & group = groups_[rows - 1][accepted];
                if (group.cycles == 0) {
                    continue;
                }
                groups.push_back({
                    {"rows", rows},
                    {"accepted", accepted},
                    {"cycles", group.cycles},
                    {"phase_us", phase_times_json(group.phase_us)},
                    {"expert_io", expert_io_json(group.expert_io)},
                });
            }
        }

        json layers = json::array();
        for (int32_t layer = 0; layer < GGML_EXPERT_IO_MAX_LAYERS; ++layer) {
            const auto & metrics = expert_io_layers_[layer];
            if (!has_metrics(metrics)) {
                continue;
            }
            layers.push_back({
                {"layer", layer},
                {"expert_io", expert_io_json(metrics)},
            });
        }

        return {
            {"task_id", task_id},
            {"mtp_enabled", mtp_enabled},
            {"cycles", cycles_},
            {"drafted", drafted_},
            {"accepted", accepted_},
            {"retries", retries_},
            {"fallbacks", fallbacks_},
            {"phase_us", phase_times_json(phase_us_)},
            {"expert_io", expert_io_json(expert_io_)},
            {"layers", layers},
            {"cycle_us_p50", percentile_upper_bound(50)},
            {"cycle_us_p95", percentile_upper_bound(95)},
            {"cycle_us_p99", percentile_upper_bound(99)},
            {"groups", groups},
        };
    }
    static uint64_t add_saturated(uint64_t left, uint64_t right) {
        return UINT64_MAX - left < right ? UINT64_MAX : left + right;
    }

    static void add_times(phase_times & dst, const phase_times & src) {
        dst.draft         = add_saturated(dst.draft, src.draft);
        dst.checkpoint    = add_saturated(dst.checkpoint, src.checkpoint);
        dst.target_decode = add_saturated(dst.target_decode, src.target_decode);
        dst.mtp_process   = add_saturated(dst.mtp_process, src.mtp_process);
        dst.sampling      = add_saturated(dst.sampling, src.sampling);
        dst.rollback      = add_saturated(dst.rollback, src.rollback);
        dst.state_commit  = add_saturated(dst.state_commit, src.state_commit);
        dst.cycle         = add_saturated(dst.cycle, src.cycle);
    }

    static void add_metrics(ggml_expert_io_metrics & dst, const ggml_expert_io_metrics & src) {
#define MTP_EXPERT_IO_ADD(field) dst.field = add_saturated(dst.field, src.field)
        MTP_EXPERT_IO_ADD(requested_experts);
        MTP_EXPERT_IO_ADD(cache_hits);
        MTP_EXPERT_IO_ADD(cache_misses);
        MTP_EXPERT_IO_ADD(recent_hits);
        MTP_EXPERT_IO_ADD(protected_hits);
        MTP_EXPERT_IO_ADD(overlap_experts);
        MTP_EXPERT_IO_ADD(loaded_experts);
        MTP_EXPERT_IO_ADD(loaded_bytes);
        MTP_EXPERT_IO_ADD(install_wall_us);
        MTP_EXPERT_IO_ADD(read_calls);
        MTP_EXPERT_IO_ADD(read_bytes);
        MTP_EXPERT_IO_ADD(read_us);
        MTP_EXPERT_IO_ADD(resident_cache_bytes);
        MTP_EXPERT_IO_ADD(prefetch_reads);
        MTP_EXPERT_IO_ADD(prefetch_bytes);
        MTP_EXPERT_IO_ADD(prefetch_opportunities);
        MTP_EXPERT_IO_ADD(prefetch_candidates);
        MTP_EXPERT_IO_ADD(prefetch_cached);
        MTP_EXPERT_IO_ADD(prefetch_uncached);
        MTP_EXPERT_IO_ADD(prefetch_policy_rejected);
        MTP_EXPERT_IO_ADD(prefetch_no_slot);
        MTP_EXPERT_IO_ADD(prefetch_pinned_out);
        MTP_EXPERT_IO_ADD(prefetch_budget_skipped);
        MTP_EXPERT_IO_ADD(prefetch_submitted);
        MTP_EXPERT_IO_ADD(prefetch_matches);
        MTP_EXPERT_IO_ADD(prefetch_uncached_matches);
        MTP_EXPERT_IO_ADD(staging_submitted);
        MTP_EXPERT_IO_ADD(staging_hits);
        MTP_EXPERT_IO_ADD(staging_misses);
        MTP_EXPERT_IO_ADD(staging_wasted);
        MTP_EXPERT_IO_ADD(staging_wait_us);
        MTP_EXPERT_IO_ADD(staging_copy_us);
        MTP_EXPERT_IO_ADD(staging_bytes);
        MTP_EXPERT_IO_ADD(prefetch_used);
        MTP_EXPERT_IO_ADD(prefetch_wasted);
        MTP_EXPERT_IO_ADD(prefetch_waits);
        MTP_EXPERT_IO_ADD(prefetch_wait_us);
        MTP_EXPERT_IO_ADD(prefetch_overlap_us);
        MTP_EXPERT_IO_ADD(overflow);
        MTP_EXPERT_IO_ADD(resident_encode_us);
        MTP_EXPERT_IO_ADD(missing_encode_us);
        MTP_EXPERT_IO_ADD(router_wait_us);
        MTP_EXPERT_IO_ADD(metal_gpu_segment_submitted);
        MTP_EXPERT_IO_ADD(metal_gpu_segment_us);
        MTP_EXPERT_IO_ADD(metal_gpu_segment_count);
#define MTP_EXPERT_IO_ADD_METAL_OP(category) \
        MTP_EXPERT_IO_ADD(metal_op_##category##_us); \
        MTP_EXPERT_IO_ADD(metal_op_##category##_count); \
        MTP_EXPERT_IO_ADD(metal_op_##category##_lost);
        GGML_EXPERT_IO_METAL_OP_CATEGORIES(MTP_EXPERT_IO_ADD_METAL_OP)
#undef MTP_EXPERT_IO_ADD_METAL_OP
        MTP_EXPERT_IO_ADD(metal_gpu_timestamp_invalid);
        MTP_EXPERT_IO_ADD(metal_gpu_command_error);
        MTP_EXPERT_IO_ADD(metal_gpu_gap_us);
        MTP_EXPERT_IO_ADD(metal_gpu_gap_count);
        MTP_EXPERT_IO_ADD(slot_mapping_us);
        MTP_EXPERT_IO_ADD(slot_mapping_calls);
        MTP_EXPERT_IO_ADD(metal_gpu_profile_overflow);
#undef MTP_EXPERT_IO_ADD
    }

    static bool has_metrics(const ggml_expert_io_metrics & metrics) {
        return metrics.requested_experts != 0 || metrics.cache_hits != 0 || metrics.cache_misses != 0 ||
               metrics.recent_hits != 0 || metrics.protected_hits != 0 || metrics.overlap_experts != 0 ||
               metrics.loaded_experts != 0 || metrics.loaded_bytes != 0 || metrics.install_wall_us != 0 ||
               metrics.read_calls != 0 || metrics.read_bytes != 0 || metrics.read_us != 0 ||
               metrics.resident_cache_bytes != 0 || metrics.prefetch_reads != 0 || metrics.prefetch_bytes != 0 ||
               metrics.prefetch_opportunities != 0 || metrics.prefetch_candidates != 0 ||
               metrics.prefetch_cached != 0 || metrics.prefetch_uncached != 0 ||
               metrics.prefetch_policy_rejected != 0 || metrics.prefetch_no_slot != 0 ||
               metrics.prefetch_pinned_out != 0 || metrics.prefetch_budget_skipped != 0 ||
               metrics.prefetch_submitted != 0 || metrics.prefetch_matches != 0 ||
               metrics.prefetch_uncached_matches != 0 ||
               metrics.staging_submitted != 0 || metrics.staging_hits != 0 ||
               metrics.staging_misses != 0 || metrics.staging_wasted != 0 ||
               metrics.staging_wait_us != 0 || metrics.staging_copy_us != 0 ||
               metrics.staging_bytes != 0 ||
               metrics.prefetch_used != 0 || metrics.prefetch_wasted != 0 || metrics.prefetch_waits != 0 ||
               metrics.prefetch_wait_us != 0 || metrics.prefetch_overlap_us != 0 || metrics.overflow != 0 ||
               metrics.resident_encode_us != 0 || metrics.missing_encode_us != 0 || metrics.router_wait_us != 0 ||
               metrics.metal_gpu_segment_submitted != 0 || metrics.metal_gpu_segment_us != 0 ||
               metrics.metal_gpu_segment_count != 0 || metrics.metal_gpu_gap_us != 0 ||
               metrics.metal_gpu_gap_count != 0 || metrics.slot_mapping_us != 0 ||
               metrics.slot_mapping_calls != 0 || metrics.metal_gpu_profile_overflow != 0 ||
               has_metal_op_metrics(metrics);
    }

    static bool has_metal_op_metrics(const ggml_expert_io_metrics & metrics) {
        if (metrics.metal_gpu_timestamp_invalid != 0 || metrics.metal_gpu_command_error != 0) {
            return true;
        }
#define MTP_EXPERT_IO_HAS_METAL_OP(category) \
        if (metrics.metal_op_##category##_us != 0 || metrics.metal_op_##category##_count != 0 || \
                metrics.metal_op_##category##_lost != 0) { \
            return true; \
        }
        GGML_EXPERT_IO_METAL_OP_CATEGORIES(MTP_EXPERT_IO_HAS_METAL_OP)
#undef MTP_EXPERT_IO_HAS_METAL_OP
        return false;
    }

    static nlohmann::ordered_json expert_io_json(const ggml_expert_io_metrics & metrics) {
        return {
            {"requested_experts", metrics.requested_experts},
            {"cache_hits", metrics.cache_hits},
            {"cache_misses", metrics.cache_misses},
            {"recent_hits", metrics.recent_hits},
            {"protected_hits", metrics.protected_hits},
            {"overlap_experts", metrics.overlap_experts},
            {"loaded_experts", metrics.loaded_experts},
            {"loaded_bytes", metrics.loaded_bytes},
            {"install_wall_us", metrics.install_wall_us},
            {"read_calls", metrics.read_calls},
            {"read_bytes", metrics.read_bytes},
            {"read_us", metrics.read_us},
            {"resident_cache_bytes", metrics.resident_cache_bytes},
            {"prefetch_reads", metrics.prefetch_reads},
            {"prefetch_bytes", metrics.prefetch_bytes},
            {"prefetch_opportunities", metrics.prefetch_opportunities},
            {"prefetch_candidates", metrics.prefetch_candidates},
            {"prefetch_cached", metrics.prefetch_cached},
            {"prefetch_uncached", metrics.prefetch_uncached},
            {"prefetch_policy_rejected", metrics.prefetch_policy_rejected},
            {"prefetch_no_slot", metrics.prefetch_no_slot},
            {"prefetch_pinned_out", metrics.prefetch_pinned_out},
            {"prefetch_budget_skipped", metrics.prefetch_budget_skipped},
            {"prefetch_submitted", metrics.prefetch_submitted},
            {"prefetch_matches", metrics.prefetch_matches},
            {"prefetch_uncached_matches", metrics.prefetch_uncached_matches},
            {"staging_submitted", metrics.staging_submitted},
            {"staging_hits", metrics.staging_hits},
            {"staging_misses", metrics.staging_misses},
            {"staging_wasted", metrics.staging_wasted},
            {"staging_wait_us", metrics.staging_wait_us},
            {"staging_copy_us", metrics.staging_copy_us},
            {"staging_bytes", metrics.staging_bytes},
            {"prefetch_used", metrics.prefetch_used},
            {"prefetch_wasted", metrics.prefetch_wasted},
            {"prefetch_waits", metrics.prefetch_waits},
            {"prefetch_wait_us", metrics.prefetch_wait_us},
            {"prefetch_overlap_us", metrics.prefetch_overlap_us},
            {"overflow", metrics.overflow},
            {"resident_encode_host_us", metrics.resident_encode_us},
            {"missing_encode_host_us", metrics.missing_encode_us},
            {"router_map_elapsed_us", metrics.router_wait_us},
            {"metal_gpu_segment_submitted", metrics.metal_gpu_segment_submitted},
            {"metal_gpu_segment_count", metrics.metal_gpu_segment_count},
            {"metal_gpu_segment_us", metrics.metal_gpu_segment_us},
#define MTP_EXPERT_IO_METAL_OP_JSON(category) \
            {"metal_op_" #category "_us", metrics.metal_op_##category##_us}, \
            {"metal_op_" #category "_count", metrics.metal_op_##category##_count}, \
            {"metal_op_" #category "_lost", metrics.metal_op_##category##_lost},
            GGML_EXPERT_IO_METAL_OP_CATEGORIES(MTP_EXPERT_IO_METAL_OP_JSON)
#undef MTP_EXPERT_IO_METAL_OP_JSON
            {"metal_gpu_timestamp_invalid", metrics.metal_gpu_timestamp_invalid},
            {"metal_gpu_command_error", metrics.metal_gpu_command_error},
            {"metal_gpu_gap_count", metrics.metal_gpu_gap_count},
            {"metal_gpu_gap_us", metrics.metal_gpu_gap_us},
            {"slot_mapping_calls", metrics.slot_mapping_calls},
            {"slot_mapping_us", metrics.slot_mapping_us},
            {"metal_gpu_profile_overflow", metrics.metal_gpu_profile_overflow},
        };
    }

    static nlohmann::ordered_json phase_times_json(const phase_times & times) {
        return {
            {"draft", times.draft},
            {"checkpoint", times.checkpoint},
            {"target_decode", times.target_decode},
            {"mtp_process", times.mtp_process},
            {"sampling", times.sampling},
            {"rollback", times.rollback},
            {"state_commit", times.state_commit},
            {"cycle", times.cycle},
        };
    }

    void add_cycle_latency(uint64_t duration_us) {
        if (duration_us == 0) {
            return;
        }
        constexpr uint64_t one_ms_us = 1000;
        const uint64_t bucket = (duration_us - 1) / one_ms_us;
        const unsigned bin = static_cast<unsigned>(std::min<uint64_t>(bucket, cycle_latency_bins_.size() - 1));
        if (bin == cycle_latency_bins_.size() - 1) {
            cycle_latency_overflow_max_us_ = std::max(cycle_latency_overflow_max_us_, duration_us);
        }
        cycle_latency_bins_[bin] = add_saturated(cycle_latency_bins_[bin], 1);
        cycle_latency_samples_ = add_saturated(cycle_latency_samples_, 1);
    }

    uint64_t percentile_upper_bound(unsigned percentile) const {
        if (cycle_latency_samples_ == 0) {
            return 0;
        }
        const uint64_t rank = (cycle_latency_samples_ * percentile + 99) / 100;
        uint64_t cumulative = 0;
        for (unsigned bin = 0; bin < cycle_latency_bins_.size(); ++bin) {
            cumulative = add_saturated(cumulative, cycle_latency_bins_[bin]);
            if (cumulative >= rank) {
                return bin == cycle_latency_bins_.size() - 1
                        ? cycle_latency_overflow_max_us_
                        : (uint64_t(bin) + 1) * 1000;
            }
        }
        return UINT64_MAX;
    }

    uint64_t cycles_ = 0;
    uint64_t drafted_ = 0;
    uint64_t accepted_ = 0;
    uint64_t retries_ = 0;
    uint64_t fallbacks_ = 0;
    phase_times phase_us_;
    std::array<std::array<verification_group, 3>, 3> groups_ {};
    std::array<uint64_t, 513> cycle_latency_bins_ {};
    uint64_t cycle_latency_samples_ = 0;
    uint64_t cycle_latency_overflow_max_us_ = 0;
    ggml_expert_io_metrics expert_io_ {};
    std::array<ggml_expert_io_metrics, GGML_EXPERT_IO_MAX_LAYERS> expert_io_layers_ {};
};

} // namespace mtp_profile
