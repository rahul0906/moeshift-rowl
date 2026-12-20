#include "mtp-profile.h"

#include "nlohmann/json.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

using json = nlohmann::json;
using phase_values = std::array<uint64_t, 8>;
using group_key = std::pair<uint8_t, uint8_t>;

static const std::array<const char *, 8> phase_names = {
    "draft", "checkpoint", "target_decode", "mtp_process",
    "sampling", "rollback", "state_commit", "cycle",
};

static phase_values values_for(uint64_t n) {
    return {n, 2*n, 3*n, 4*n, 5*n, 6*n, 7*n, 1000*n + 100};
}

static mtp_profile::phase_times phases_for(uint64_t n) {
    const auto values = values_for(n);
    return {values[0], values[1], values[2], values[3],
            values[4], values[5], values[6], values[7]};
}

static void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static void add_values(phase_values & total, const phase_values & values) {
    for (size_t i = 0; i < total.size(); ++i) {
        total[i] += values[i];
    }
}

static void check_phase_values(const json & actual, const phase_values & expected) {
    for (size_t i = 0; i < phase_names.size(); ++i) {
        require(actual.at(phase_names[i]).get<uint64_t>() == expected[i],
                std::string("incorrect phase sum for ") + phase_names[i]);
    }
}

static void check_prefetch_accounting(const json & metrics) {
    const auto candidates = metrics.at("prefetch_candidates").get<uint64_t>();
    const auto cached = metrics.at("prefetch_cached").get<uint64_t>();
    const auto uncached = metrics.at("prefetch_uncached").get<uint64_t>();
    const auto rejected = metrics.at("prefetch_policy_rejected").get<uint64_t>();
    const auto no_slot = metrics.at("prefetch_no_slot").get<uint64_t>();
    const auto pinned_out = metrics.at("prefetch_pinned_out").get<uint64_t>();
    const auto budget_skipped = metrics.at("prefetch_budget_skipped").get<uint64_t>();
    const auto submitted = metrics.at("prefetch_submitted").get<uint64_t>();
    const auto matches = metrics.at("prefetch_matches").get<uint64_t>();
    const auto uncached_matches = metrics.at("prefetch_uncached_matches").get<uint64_t>();
    require(candidates == cached + uncached,
            "prefetch candidates did not split into cached and uncached");
    require(uncached == rejected + no_slot + budget_skipped + submitted,
            "uncached prefetch candidates did not reconcile to their outcomes");
    require(pinned_out <= no_slot, "pinned prefetch candidates exceeded no-slot outcomes");
    require(uncached_matches <= matches && uncached_matches <= uncached,
            "uncached prefetch matches were not a subset");
}

static void check_metal_op_accounting(const json & metrics) {
#define TEST_METAL_OP_CATEGORY(category) #category,
    constexpr const char * categories[] = {
        GGML_EXPERT_IO_METAL_OP_CATEGORIES(TEST_METAL_OP_CATEGORY)
    };
#undef TEST_METAL_OP_CATEGORY
    uint64_t count = 0;
    uint64_t duration_us = 0;
    for (const char * category : categories) {
        const auto prefix = std::string("metal_op_") + category + "_";
        count += metrics.at(prefix + "count").get<uint64_t>();
        duration_us += metrics.at(prefix + "us").get<uint64_t>();
        require(metrics.contains(prefix + "lost"), "Metal operation loss counter was not serialized");
    }
    require(metrics.contains("metal_gpu_timestamp_invalid") && metrics.contains("metal_gpu_command_error"),
            "Metal timestamp and command error counters were not serialized");
    require(count == metrics.at("metal_gpu_segment_count").get<uint64_t>(),
            "Metal operation bucket counts did not sum to measured segments");
    require(duration_us == metrics.at("metal_gpu_segment_us").get<uint64_t>(),
            "Metal operation bucket durations did not sum to measured time");
}

static json parse_profile(const std::string & line) {
    constexpr const char * prefix = "[mtp-profile] ";
    const std::string marker(prefix);
    require(line.compare(0, marker.size(), marker) == 0, "missing profile log prefix");
    return json::parse(line.substr(marker.size()));
}

int main() {
    try {
        ggml_expert_io_profile_reset();
        ggml_expert_io_metrics ignored_io {};
        ignored_io.requested_experts = 99;
        ggml_expert_io_profile_record(4, &ignored_io);
        require(!ggml_expert_io_profile_is_active(), "expert I/O capture unexpectedly active after reset");

        const uint64_t first_io_cycle = ggml_expert_io_profile_begin_cycle();
        require(ggml_expert_io_profile_is_active(), "expert I/O capture did not start");
        require(ggml_expert_io_profile_current_cycle() == first_io_cycle,
                "expert I/O cycle token was not current");
        ggml_expert_io_metrics layer7_first {};
        layer7_first.requested_experts = 1;
        layer7_first.cache_hits = 1;
        layer7_first.read_calls = 1;
        layer7_first.read_bytes = 1024;
        layer7_first.prefetch_opportunities = 1;
        layer7_first.prefetch_candidates = 5;
        layer7_first.prefetch_cached = 1;
        layer7_first.prefetch_uncached = 4;
        layer7_first.prefetch_policy_rejected = 1;
        layer7_first.prefetch_no_slot = 1;
        layer7_first.prefetch_budget_skipped = 1;
        layer7_first.prefetch_submitted = 1;
        layer7_first.prefetch_matches = 2;
        layer7_first.prefetch_uncached_matches = 1;
        layer7_first.staging_submitted = 2;
        layer7_first.staging_hits = 1;
        layer7_first.staging_misses = 3;
        layer7_first.staging_wasted = 1;
        layer7_first.staging_wait_us = 40;
        layer7_first.staging_copy_us = 80;
        layer7_first.staging_bytes = 4096;
        layer7_first.metal_gpu_segment_submitted = 4;
        layer7_first.metal_gpu_segment_count = 3;
        layer7_first.metal_gpu_segment_us = 130;
        layer7_first.metal_op_router_count = 1;
        layer7_first.metal_op_router_us = 30;
        layer7_first.metal_op_resident_count = 1;
        layer7_first.metal_op_resident_us = 40;
        layer7_first.metal_op_attention_count = 1;
        layer7_first.metal_op_attention_us = 60;
        layer7_first.metal_op_full_lost = 2;
        layer7_first.metal_op_linear_lost = 1;
        layer7_first.metal_gpu_timestamp_invalid = 3;
        layer7_first.metal_gpu_command_error = 2;
        layer7_first.metal_gpu_gap_count = 2;
        layer7_first.metal_gpu_gap_us = 90;
        layer7_first.slot_mapping_calls = 1;
        layer7_first.slot_mapping_us = 22;
        layer7_first.metal_gpu_profile_overflow = 1;
        ggml_expert_io_profile_record(7, &layer7_first);
        ggml_expert_io_metrics layer7_second {};
        layer7_second.requested_experts = 2;
        layer7_second.cache_misses = 2;
        layer7_second.loaded_bytes = 2048;
        layer7_second.prefetch_opportunities = 1;
        layer7_second.prefetch_candidates = 3;
        layer7_second.prefetch_cached = 1;
        layer7_second.prefetch_uncached = 2;
        layer7_second.prefetch_no_slot = 1;
        layer7_second.prefetch_pinned_out = 1;
        layer7_second.prefetch_submitted = 1;
        layer7_second.prefetch_matches = 2;
        layer7_second.prefetch_uncached_matches = 1;
        layer7_second.staging_submitted = 3;
        layer7_second.staging_hits = 2;
        layer7_second.staging_misses = 1;
        layer7_second.staging_wasted = 2;
        layer7_second.staging_wait_us = 60;
        layer7_second.staging_copy_us = 90;
        ggml_expert_io_metrics layer9 {};
        layer9.requested_experts = 3;
        layer9.protected_hits = 3;
        layer9.read_us = 70;
        layer9.prefetch_opportunities = 1;
        layer9.prefetch_candidates = 4;
        layer9.prefetch_uncached = 4;
        layer9.prefetch_policy_rejected = 1;
        layer9.prefetch_no_slot = 1;
        layer9.prefetch_pinned_out = 1;
        layer9.prefetch_submitted = 2;
        layer9.prefetch_matches = 2;
        layer9.prefetch_uncached_matches = 2;
        layer9.staging_submitted = 1;
        layer9.staging_hits = 1;
        layer9.staging_wait_us = 5;
        layer9.staging_copy_us = 10;
        layer9.staging_bytes = 8192;
        ggml_expert_io_profile_record(9, &layer9);
        ggml_expert_io_metrics totals_only {};
        totals_only.overlap_experts = 4;
        ggml_expert_io_profile_record(-1, &totals_only);

        ggml_expert_io_profile_close_cycle();
        require(!ggml_expert_io_profile_is_active(), "expert I/O capture stayed active after close");
        require(ggml_expert_io_profile_current_cycle() == 0,
                "closed expert I/O cycle remained available for new submissions");
        ggml_expert_io_metrics ignored_while_closed {};
        ignored_while_closed.requested_experts = 50;
        ggml_expert_io_profile_record(8, &ignored_while_closed);
        require(ggml_expert_io_profile_begin_cycle() == 0,
                "a pending expert I/O epoch was overwritten before completion records drained");
        ggml_expert_io_metrics late_completion {};
        late_completion.metal_gpu_segment_submitted = 1;
        late_completion.metal_gpu_segment_count = 1;
        late_completion.metal_gpu_segment_us = 40;
        late_completion.metal_op_missing_count = 1;
        late_completion.metal_op_missing_us = 40;
        late_completion.metal_op_projection_lost = 1;
        late_completion.metal_gpu_timestamp_invalid = 1;
        late_completion.metal_gpu_command_error = 1;
        late_completion.metal_gpu_gap_count = 1;
        late_completion.metal_gpu_gap_us = 30;
        late_completion.slot_mapping_calls = 2;
        late_completion.slot_mapping_us = 18;
        ggml_expert_io_profile_record_for_cycle(first_io_cycle, 9, &late_completion);
        require(ggml_expert_io_profile_resume_cycle(first_io_cycle),
                "closed expert I/O cycle could not resume for another target batch");
        ggml_expert_io_profile_record(7, &layer7_second);
        ggml_expert_io_profile_close_cycle();
        ggml_expert_io_profile_record_for_cycle(first_io_cycle, 9, &late_completion);

        static ggml_expert_io_snapshot io_snapshot {};
        ggml_expert_io_profile_end_cycle(&io_snapshot);
        require(!ggml_expert_io_profile_is_active(), "expert I/O capture stayed active after end");
        require(io_snapshot.metrics.requested_experts == 6, "expert I/O request count did not aggregate");
        require(io_snapshot.metrics.read_calls == 1, "expert I/O reads did not aggregate");
        require(io_snapshot.metrics.read_bytes == 1024, "expert I/O bytes did not aggregate");
        require(io_snapshot.metrics.loaded_bytes == 2048, "expert I/O loaded bytes did not aggregate");
        require(io_snapshot.metrics.read_us == 70, "expert I/O read time did not aggregate");
        require(io_snapshot.metrics.prefetch_opportunities == 3 &&
                        io_snapshot.metrics.prefetch_candidates == 12 &&
                        io_snapshot.metrics.prefetch_cached == 2 &&
                        io_snapshot.metrics.prefetch_uncached == 10,
                "prefetch opportunity or candidate totals did not aggregate");
        require(io_snapshot.metrics.prefetch_policy_rejected == 2 &&
                        io_snapshot.metrics.prefetch_no_slot == 3 &&
                        io_snapshot.metrics.prefetch_pinned_out == 2 &&
                        io_snapshot.metrics.prefetch_budget_skipped == 1 &&
                        io_snapshot.metrics.prefetch_submitted == 4,
                "prefetch candidate outcomes did not aggregate");
        require(io_snapshot.metrics.prefetch_matches == 6 &&
                        io_snapshot.metrics.prefetch_uncached_matches == 4,
                "same-cycle prefetch match totals did not aggregate");
        require(io_snapshot.metrics.staging_submitted == 6 &&
                        io_snapshot.metrics.staging_hits == 4 &&
                        io_snapshot.metrics.staging_misses == 4 &&
                        io_snapshot.metrics.staging_wasted == 3,
                "staging demand and submission counters did not aggregate");
        require(io_snapshot.metrics.staging_wait_us == 105 &&
                        io_snapshot.metrics.staging_copy_us == 180 &&
                        io_snapshot.metrics.staging_bytes == 12288,
                "staging timings or allocated payload bytes did not aggregate");
        require(io_snapshot.metrics.overlap_experts == 4, "totals-only event was omitted");
        require(io_snapshot.metrics.metal_gpu_segment_submitted == 6,
                "tagged GPU segment submissions did not aggregate through close");
        require(io_snapshot.metrics.metal_gpu_segment_count == 5,
                "completed GPU segment coverage count did not aggregate");
        require(io_snapshot.metrics.metal_gpu_segment_us == 210,
                "GPU segment elapsed time did not aggregate");
        require(io_snapshot.metrics.metal_op_full_lost == 2 &&
                        io_snapshot.metrics.metal_op_linear_lost == 1 &&
                        io_snapshot.metrics.metal_op_projection_lost == 2,
                "invalid-timestamp Metal operation losses did not aggregate");
        require(io_snapshot.metrics.metal_gpu_timestamp_invalid == 5 &&
                        io_snapshot.metrics.metal_gpu_command_error == 4,
                "GPU timestamp and command errors did not aggregate");
        require(io_snapshot.metrics.metal_op_router_count == 1 &&
                        io_snapshot.metrics.metal_op_router_us == 30 &&
                        io_snapshot.metrics.metal_op_resident_count == 1 &&
                        io_snapshot.metrics.metal_op_resident_us == 40 &&
                        io_snapshot.metrics.metal_op_missing_count == 2 &&
                        io_snapshot.metrics.metal_op_missing_us == 80 &&
                        io_snapshot.metrics.metal_op_attention_count == 1 &&
                        io_snapshot.metrics.metal_op_attention_us == 60,
                "categorized Metal operation counters did not aggregate");
        require(io_snapshot.metrics.metal_gpu_gap_count == 4 && io_snapshot.metrics.metal_gpu_gap_us == 150,
                "GPU gap coverage did not aggregate");
        require(io_snapshot.metrics.slot_mapping_calls == 5 && io_snapshot.metrics.slot_mapping_us == 58,
                "slot mapping counters did not aggregate");
        require(io_snapshot.metrics.metal_gpu_profile_overflow == 1,
                "GPU profile overflow was omitted");
        require(io_snapshot.layer_count == 2, "expert I/O layer distribution has wrong size");
        require(io_snapshot.layers[0].layer == 7 && io_snapshot.layers[0].metrics.requested_experts == 3 &&
                        io_snapshot.layers[0].metrics.metal_gpu_segment_count == 3,
                "layer 7 expert I/O counters did not aggregate");
        require(io_snapshot.layers[1].layer == 9 && io_snapshot.layers[1].metrics.protected_hits == 3 &&
                        io_snapshot.layers[1].metrics.metal_gpu_segment_count == 2,
                "layer 9 expert I/O counters did not aggregate");

        ggml_expert_io_profile_record(4, &ignored_io);
        static ggml_expert_io_snapshot ignored_snapshot {};
        ggml_expert_io_profile_end_cycle(&ignored_snapshot);
        require(ignored_snapshot.metrics.requested_experts == 0,
                "expert I/O event outside a capture was retained");
        const uint64_t second_io_cycle = ggml_expert_io_profile_begin_cycle();
        require(second_io_cycle != first_io_cycle, "expert I/O cycle token was reused");
        ggml_expert_io_profile_record_for_cycle(first_io_cycle, 4, &ignored_io);
        static ggml_expert_io_snapshot cleared_snapshot {};
        ggml_expert_io_profile_end_cycle(&cleared_snapshot);
        require(cleared_snapshot.metrics.requested_experts == 0 && cleared_snapshot.layer_count == 0,
                "starting a new expert I/O capture did not clear previous counters");
        ggml_expert_io_profile_reset();

        mtp_profile::request_metrics metrics;
        phase_values expected_total{};
        std::map<group_key, phase_values> expected_groups;
        std::map<group_key, uint64_t> expected_group_cycles;

        metrics.add_drafted(2);
        metrics.add_drafted(3);
        metrics.add_accepted(1);
        metrics.add_accepted(2);

        uint64_t sequence = 1;
        for (uint8_t rows = 1; rows <= 3; ++rows) {
            for (uint8_t accepted = 0; accepted < rows; ++accepted) {
                const auto values = values_for(sequence);
                const group_key key{rows, accepted};
                add_values(expected_total, values);
                add_values(expected_groups[key], values);
                ++expected_group_cycles[key];
                metrics.record_cycle(rows, accepted, phases_for(sequence), false, false);
                ++sequence;
            }
        }

        // Exercise aggregation into an existing bucket and both event counters.
        const auto retry_values = values_for(100);
        add_values(expected_total, retry_values);
        add_values(expected_groups[{3, 1}], retry_values);
        ++expected_group_cycles[{3, 1}];
        metrics.record_cycle(3, 1, phases_for(100), true, false);
        metrics.record_expert_io(3, 1, io_snapshot);

        const auto fallback_values = values_for(10);
        add_values(expected_total, fallback_values);
        add_values(expected_groups[{1, 0}], fallback_values);
        ++expected_group_cycles[{1, 0}];
        metrics.record_cycle(1, 0, phases_for(10), false, true);

        // Out-of-range combinations are ignored without changing totals.
        metrics.record_cycle(0, 0, phases_for(200), true, true);
        metrics.record_cycle(1, 1, phases_for(200), true, true);
        metrics.record_cycle(3, 3, phases_for(200), true, true);
        metrics.record_cycle(4, 0, phases_for(200), true, true);

        const auto enabled = parse_profile(metrics.to_json_line(17, true));
        require(enabled.at("task_id").get<int>() == 17, "task id was not serialized");
        require(enabled.at("mtp_enabled").get<bool>(), "enabled flag was not serialized");
        require(enabled.at("cycles").get<uint64_t>() == 8, "invalid cycle count");
        require(enabled.at("drafted").get<uint64_t>() == 5, "drafted token count did not accumulate");
        require(enabled.at("accepted").get<uint64_t>() == 3, "accepted token count did not accumulate");
        require(enabled.at("retries").get<uint64_t>() == 1, "retry count included an invalid bucket");
        require(enabled.at("fallbacks").get<uint64_t>() == 1, "fallback count included an invalid bucket");
        require(enabled.at("expert_io").at("requested_experts").get<uint64_t>() == 6,
                "request expert I/O counters were not serialized");
        require(enabled.at("expert_io").at("read_bytes").get<uint64_t>() == 1024,
                "request expert I/O bytes were not serialized");
        check_prefetch_accounting(enabled.at("expert_io"));
        require(enabled.at("expert_io").at("prefetch_opportunities").get<uint64_t>() == 3 &&
                        enabled.at("expert_io").at("prefetch_candidates").get<uint64_t>() == 12 &&
                        enabled.at("expert_io").at("prefetch_cached").get<uint64_t>() == 2 &&
                        enabled.at("expert_io").at("prefetch_uncached").get<uint64_t>() == 10 &&
                        enabled.at("expert_io").at("prefetch_pinned_out").get<uint64_t>() == 2 &&
                        enabled.at("expert_io").at("prefetch_matches").get<uint64_t>() == 6 &&
                        enabled.at("expert_io").at("prefetch_uncached_matches").get<uint64_t>() == 4,
                "request prefetch decision counters were not serialized");
        require(enabled.at("expert_io").at("staging_submitted").get<uint64_t>() == 6 &&
                        enabled.at("expert_io").at("staging_hits").get<uint64_t>() == 4 &&
                        enabled.at("expert_io").at("staging_misses").get<uint64_t>() == 4 &&
                        enabled.at("expert_io").at("staging_wasted").get<uint64_t>() == 3 &&
                        enabled.at("expert_io").at("staging_wait_us").get<uint64_t>() == 105 &&
                        enabled.at("expert_io").at("staging_copy_us").get<uint64_t>() == 180 &&
                        enabled.at("expert_io").at("staging_bytes").get<uint64_t>() == 12288,
                "request staging counters were not serialized");
        require(enabled.at("expert_io").at("metal_gpu_segment_submitted").get<uint64_t>() == 6,
                "request tagged GPU segment submissions were not serialized");
        require(enabled.at("expert_io").at("metal_gpu_segment_count").get<uint64_t>() == 5,
                "request measured GPU segment coverage was not serialized");
        require(enabled.at("expert_io").at("metal_gpu_segment_us").get<uint64_t>() == 210,
                "request GPU segment time was not serialized");
        check_metal_op_accounting(enabled.at("expert_io"));
        require(enabled.at("expert_io").at("metal_op_router_count").get<uint64_t>() == 1 &&
                        enabled.at("expert_io").at("metal_op_missing_count").get<uint64_t>() == 2 &&
                        enabled.at("expert_io").at("metal_op_attention_us").get<uint64_t>() == 60,
                "request categorized Metal operation metrics were not serialized");
        require(enabled.at("expert_io").at("metal_op_full_lost").get<uint64_t>() == 2 &&
                        enabled.at("expert_io").at("metal_op_linear_lost").get<uint64_t>() == 1 &&
                        enabled.at("expert_io").at("metal_op_projection_lost").get<uint64_t>() == 2 &&
                        enabled.at("expert_io").at("metal_gpu_timestamp_invalid").get<uint64_t>() == 5 &&
                        enabled.at("expert_io").at("metal_gpu_command_error").get<uint64_t>() == 4,
                "request Metal timestamp losses or command errors were not serialized");
        require(enabled.at("expert_io").at("metal_gpu_profile_overflow").get<uint64_t>() == 1,
                "request GPU profile overflow was not serialized");
        require(enabled.at("expert_io").at("metal_gpu_gap_count").get<uint64_t>() == 4 &&
                        enabled.at("expert_io").at("metal_gpu_gap_us").get<uint64_t>() == 150,
                "request GPU gap counters were not serialized");
        require(enabled.at("expert_io").at("slot_mapping_calls").get<uint64_t>() == 5 &&
                        enabled.at("expert_io").at("slot_mapping_us").get<uint64_t>() == 58,
                "request slot-mapping counters were not serialized");
        require(enabled.at("layers").size() == 2, "per-layer expert I/O counters were not serialized");
        require(enabled.at("layers").at(0).at("layer").get<int>() == 7,
                "per-layer expert I/O order was not stable");
        require(enabled.at("layers").at(0).at("expert_io").at("loaded_bytes").get<uint64_t>() == 2048,
                "per-layer expert I/O counters were not serialized");
        require(enabled.at("layers").at(0).at("expert_io").at("metal_gpu_segment_count").get<uint64_t>() == 3,
                "per-layer GPU segment coverage was not serialized");
        require(enabled.at("layers").at(0).at("expert_io").at("metal_op_router_count").get<uint64_t>() == 1 &&
                        enabled.at("layers").at(1).at("expert_io").at("metal_op_missing_count").get<uint64_t>() == 2,
                "per-layer categorized Metal operation metrics were not serialized");
        require(enabled.at("layers").at(0).at("expert_io").at("slot_mapping_calls").get<uint64_t>() == 1,
                "per-layer slot-mapping count was not serialized");
        require(enabled.at("layers").at(0).at("expert_io").at("staging_submitted").get<uint64_t>() == 5 &&
                        enabled.at("layers").at(0).at("expert_io").at("staging_bytes").get<uint64_t>() == 4096 &&
                        enabled.at("layers").at(1).at("expert_io").at("staging_bytes").get<uint64_t>() == 8192,
                "per-layer staging counters were not serialized or aggregated once per layer");
        check_phase_values(enabled.at("phase_us"), expected_total);

        const auto p50 = enabled.at("cycle_us_p50").get<uint64_t>();
        const auto p95 = enabled.at("cycle_us_p95").get<uint64_t>();
        const auto p99 = enabled.at("cycle_us_p99").get<uint64_t>();
        require(p50 >= 4100 && p50 <= 5000, "p50 bucket does not cover the middle cycle");
        require(p95 >= 100100 && p95 <= 101000, "p95 bucket does not cover the slowest cycle");
        require(p99 >= 100100 && p99 <= 101000, "p99 bucket does not cover the slowest cycle");
        require(p95 >= p50 && p99 >= p95, "percentile buckets are out of order");

        const auto & groups = enabled.at("groups");
        require(groups.size() == 6, "empty or invalid row/acceptance groups were serialized");
        for (const auto & item : groups) {
            const group_key key{item.at("rows").get<uint8_t>(), item.at("accepted").get<uint8_t>()};
            require(expected_groups.count(key) == 1, "unexpected row/acceptance group");
            require(item.at("cycles").get<uint64_t>() == expected_group_cycles.at(key),
                    "incorrect cycles in row/acceptance group");
            check_phase_values(item.at("phase_us"), expected_groups.at(key));
            require(item.contains("expert_io"), "row/acceptance group omitted expert I/O counters");
            check_prefetch_accounting(item.at("expert_io"));
            check_metal_op_accounting(item.at("expert_io"));
            if (key == group_key{3, 1}) {
                require(item.at("expert_io").at("requested_experts").get<uint64_t>() == 6,
                        "group expert I/O counters were not serialized");
                require(item.at("expert_io").at("prefetch_opportunities").get<uint64_t>() == 3 &&
                                item.at("expert_io").at("prefetch_policy_rejected").get<uint64_t>() == 2 &&
                                item.at("expert_io").at("prefetch_no_slot").get<uint64_t>() == 3 &&
                                item.at("expert_io").at("prefetch_budget_skipped").get<uint64_t>() == 1 &&
                                item.at("expert_io").at("prefetch_submitted").get<uint64_t>() == 4,
                        "group prefetch outcomes were not serialized");
                require(item.at("expert_io").at("staging_submitted").get<uint64_t>() == 6 &&
                                item.at("expert_io").at("staging_hits").get<uint64_t>() == 4 &&
                                item.at("expert_io").at("staging_misses").get<uint64_t>() == 4 &&
                                item.at("expert_io").at("staging_bytes").get<uint64_t>() == 12288,
                        "group staging counters were not serialized");
                require(item.at("expert_io").at("metal_gpu_segment_submitted").get<uint64_t>() == 6 &&
                                item.at("expert_io").at("metal_gpu_segment_count").get<uint64_t>() == 5 &&
                                item.at("expert_io").at("metal_gpu_gap_count").get<uint64_t>() == 4 &&
                                item.at("expert_io").at("slot_mapping_calls").get<uint64_t>() == 5,
                        "group GPU segment coverage was not serialized");
                require(item.at("expert_io").at("metal_op_router_count").get<uint64_t>() == 1 &&
                                item.at("expert_io").at("metal_op_missing_count").get<uint64_t>() == 2 &&
                                item.at("expert_io").at("metal_op_attention_count").get<uint64_t>() == 1,
                        "group categorized Metal operation counts were not serialized");
            }
            expected_groups.erase(key);
        }
        require(expected_groups.empty(), "a populated row/acceptance group was omitted");

        // Disabled serialization remains valid JSON and preserves the flag.
        const auto disabled = parse_profile(metrics.to_json_line(18, false));
        require(!disabled.at("mtp_enabled").get<bool>(), "disabled flag was not serialized");
        require(disabled.at("cycles").get<uint64_t>() == 8, "disabled serialization changed metrics");
        check_metal_op_accounting(disabled.at("expert_io"));
        require(disabled.at("expert_io").at("metal_op_full_lost").get<uint64_t>() == 2 &&
                        disabled.at("expert_io").at("metal_gpu_timestamp_invalid").get<uint64_t>() == 5 &&
                        disabled.at("expert_io").at("metal_gpu_command_error").get<uint64_t>() == 4,
                "Metal errors were omitted when the MTP mode flag was disabled");

        metrics.reset();
        const auto cleared = parse_profile(metrics.to_json_line(19, false));
        require(cleared.at("task_id").get<int>() == 19, "reset serialization lost task id");
        require(!cleared.at("mtp_enabled").get<bool>(), "reset disabled flag was not serialized");
        require(cleared.at("cycles").get<uint64_t>() == 0, "reset did not clear cycles");
        require(cleared.at("drafted").get<uint64_t>() == 0, "reset did not clear drafted count");
        require(cleared.at("accepted").get<uint64_t>() == 0, "reset did not clear accepted count");
        require(cleared.at("retries").get<uint64_t>() == 0, "reset did not clear retries");
        require(cleared.at("fallbacks").get<uint64_t>() == 0, "reset did not clear fallbacks");
        require(cleared.at("cycle_us_p50").get<uint64_t>() == 0, "reset did not clear p50 samples");
        require(cleared.at("cycle_us_p95").get<uint64_t>() == 0, "reset did not clear p95 samples");
        require(cleared.at("cycle_us_p99").get<uint64_t>() == 0, "reset did not clear p99 samples");
        require(cleared.at("groups").empty(), "reset did not clear row/acceptance groups");
        require(cleared.at("expert_io").at("requested_experts").get<uint64_t>() == 0,
                "reset did not clear expert I/O counters");
        require(cleared.at("expert_io").at("staging_submitted").get<uint64_t>() == 0 &&
                        cleared.at("expert_io").at("staging_bytes").get<uint64_t>() == 0,
                "reset did not clear staging counters");
        require(cleared.at("expert_io").at("metal_op_router_count").get<uint64_t>() == 0 &&
                        cleared.at("expert_io").at("metal_op_router_us").get<uint64_t>() == 0,
                "reset did not clear categorized Metal operation counters");
        require(cleared.at("layers").empty(), "reset did not clear per-layer expert I/O counters");
        check_phase_values(cleared.at("phase_us"), phase_values{});

        mtp_profile::request_metrics overflow_metrics;
        mtp_profile::phase_times long_cycle{};
        long_cycle.cycle = 600001;
        overflow_metrics.record_cycle(2, 1, long_cycle, false, false);
        const auto overflow = parse_profile(overflow_metrics.to_json_line(20, true));
        require(overflow.at("cycle_us_p50").get<uint64_t>() == 600001,
                "overflow bucket did not retain the maximum observed duration");
        require(overflow.at("cycle_us_p95").get<uint64_t>() == 600001,
                "overflow p95 did not retain the maximum observed duration");
        require(overflow.at("cycle_us_p99").get<uint64_t>() == 600001,
                "overflow p99 did not retain the maximum observed duration");

        mtp_profile::request_metrics large_profile;
        auto large_snapshot = std::make_unique<ggml_expert_io_snapshot>();
        large_snapshot->layer_count = GGML_EXPERT_IO_MAX_LAYERS;
        for (uint32_t layer = 0; layer < large_snapshot->layer_count; ++layer) {
            auto & entry = large_snapshot->layers[layer];
            entry.layer = static_cast<int32_t>(layer);
            entry.metrics.requested_experts = UINT64_MAX;
            entry.metrics.read_bytes = UINT64_MAX;
            entry.metrics.read_us = UINT64_MAX;
            entry.metrics.cache_misses = UINT64_MAX;
            entry.metrics.loaded_bytes = UINT64_MAX;
            entry.metrics.prefetch_opportunities = UINT64_MAX;
            entry.metrics.prefetch_candidates = UINT64_MAX;
            entry.metrics.prefetch_cached = UINT64_MAX;
            entry.metrics.prefetch_uncached = UINT64_MAX;
            entry.metrics.prefetch_policy_rejected = UINT64_MAX;
            entry.metrics.prefetch_no_slot = UINT64_MAX;
            entry.metrics.prefetch_pinned_out = UINT64_MAX;
            entry.metrics.prefetch_budget_skipped = UINT64_MAX;
            entry.metrics.prefetch_submitted = UINT64_MAX;
            entry.metrics.prefetch_matches = UINT64_MAX;
            entry.metrics.prefetch_uncached_matches = UINT64_MAX;
            entry.metrics.staging_submitted = UINT64_MAX;
            entry.metrics.staging_hits = UINT64_MAX;
            entry.metrics.staging_misses = UINT64_MAX;
            entry.metrics.staging_wasted = UINT64_MAX;
            entry.metrics.staging_wait_us = UINT64_MAX;
            entry.metrics.staging_copy_us = UINT64_MAX;
            entry.metrics.staging_bytes = UINT64_MAX;
#define TEST_SET_METAL_OP_MAX(category) \
            entry.metrics.metal_op_##category##_us = UINT64_MAX; \
            entry.metrics.metal_op_##category##_count = UINT64_MAX; \
            entry.metrics.metal_op_##category##_lost = UINT64_MAX;
            GGML_EXPERT_IO_METAL_OP_CATEGORIES(TEST_SET_METAL_OP_MAX)
#undef TEST_SET_METAL_OP_MAX
            entry.metrics.metal_gpu_timestamp_invalid = UINT64_MAX;
            entry.metrics.metal_gpu_command_error = UINT64_MAX;
        }
        large_profile.record_expert_io(1, 0, *large_snapshot);
        const auto profile_lines = large_profile.to_json_lines(21, false);
        require(profile_lines.size() > 1, "large expert I/O profile did not split its layer array");
        size_t serialized_layers = 0;
        for (size_t i = 0; i < profile_lines.size(); ++i) {
            require(profile_lines[i].size() <= 128 * 1024, "profile line exceeded the 128 KiB limit");
            if (i == 0) {
                const auto header = parse_profile(profile_lines[i]);
                require(header.at("layers_split").get<bool>(), "split profile omitted its split marker");
                require(header.at("layers_parts").get<size_t>() == profile_lines.size() - 1,
                        "split profile reported the wrong part count");
            } else {
                constexpr const char * prefix = "[mtp-profile-layers] ";
                require(profile_lines[i].compare(0, std::strlen(prefix), prefix) == 0,
                        "layer continuation had the wrong prefix");
                const auto part = json::parse(profile_lines[i].substr(std::strlen(prefix)));
                serialized_layers += part.at("layers").size();
            }
        }
        require(serialized_layers == GGML_EXPERT_IO_MAX_LAYERS,
                "split profile omitted some layer entries");

        mtp_profile::request_metrics prefetch_only_profile;
        static ggml_expert_io_snapshot prefetch_only_snapshot {};
        prefetch_only_snapshot.layers[0].layer = 10;
        prefetch_only_snapshot.layers[0].metrics.prefetch_opportunities = 1;
        prefetch_only_snapshot.layers[0].metrics.prefetch_candidates = 1;
        prefetch_only_snapshot.layers[0].metrics.prefetch_uncached = 1;
        prefetch_only_snapshot.layers[0].metrics.prefetch_policy_rejected = 1;
        prefetch_only_snapshot.layers[1].layer = 11;
        prefetch_only_snapshot.layers[1].metrics.staging_submitted = 1;
        prefetch_only_snapshot.layers[1].metrics.staging_bytes = 256;
        prefetch_only_snapshot.layers[2].layer = 12;
        prefetch_only_snapshot.layers[2].metrics.metal_op_other_count = 1;
        prefetch_only_snapshot.layers[2].metrics.metal_op_other_us = 123;
        prefetch_only_snapshot.layers[3].layer = 13;
        prefetch_only_snapshot.layers[3].metrics.metal_op_full_lost = 1;
        prefetch_only_snapshot.layers[4].layer = 14;
        prefetch_only_snapshot.layers[4].metrics.metal_gpu_timestamp_invalid = 1;
        prefetch_only_snapshot.layers[5].layer = 15;
        prefetch_only_snapshot.layers[5].metrics.metal_gpu_command_error = 1;
        prefetch_only_snapshot.layer_count = 6;
        prefetch_only_profile.record_expert_io(1, 0, prefetch_only_snapshot);
        const auto prefetch_only = parse_profile(prefetch_only_profile.to_json_line(22, false));
        require(prefetch_only.at("layers").size() == 6 &&
                        prefetch_only.at("layers").at(0).at("layer").get<int>() == 10 &&
                        prefetch_only.at("layers").at(0).at("expert_io").at("prefetch_opportunities").get<uint64_t>() == 1 &&
                        prefetch_only.at("layers").at(1).at("layer").get<int>() == 11 &&
                        prefetch_only.at("layers").at(1).at("expert_io").at("staging_submitted").get<uint64_t>() == 1 &&
                        prefetch_only.at("layers").at(2).at("layer").get<int>() == 12 &&
                        prefetch_only.at("layers").at(2).at("expert_io").at("metal_op_other_count").get<uint64_t>() == 1 &&
                        prefetch_only.at("layers").at(3).at("expert_io").at("metal_op_full_lost").get<uint64_t>() == 1 &&
                        prefetch_only.at("layers").at(4).at("expert_io").at("metal_gpu_timestamp_invalid").get<uint64_t>() == 1 &&
                        prefetch_only.at("layers").at(5).at("expert_io").at("metal_gpu_command_error").get<uint64_t>() == 1,
                "layer with only prefetch, staging, or Metal operation/error counters was omitted");
        check_prefetch_accounting(prefetch_only.at("expert_io"));
    } catch (const std::exception & error) {
        std::cerr << "MTP profile test failed: " << error.what() << '\n';
        return 1;
    }

    std::cout << "Qwen4 MTP profile counters, buckets, reset and JSON: PASS\n";
    return 0;
}
