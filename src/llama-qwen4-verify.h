#pragma once

#include "llama-model.h"

#include <cstdlib>
#include <cstring>

// One known token and up to two MTP proposals, verified by the target.
namespace qwen4_verify {
constexpr int proposals  = 2;
constexpr int rows       = proposals + 1;
constexpr int experts    = 8;
constexpr int max_routes = rows*experts;

inline int prefetch_read_limit() {
    static const int limit = []() {
        const char * value = std::getenv("LLAMA_MOE_QWEN4_VERIFY_PREFETCH");
        if (value != nullptr && std::strcmp(value, "1") == 0) return 1;
        if (value != nullptr && std::strcmp(value, "2") == 0) return 2;
        return 0;
    }();
    return limit;
}

inline bool supported(const llama_model & model) {
    const auto & h = model.hparams;
    return model.arch == LLM_ARCH_QWEN4EXP && h.n_embd == 2048 && h.n_expert == 256 &&
           h.n_expert_used == experts && h.n_layer == 41 && h.nextn_predict_layers == 1 &&
           model.moe_slot_bank_size() == 256;
}
} // namespace qwen4_verify
