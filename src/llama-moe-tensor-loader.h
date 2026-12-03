#pragma once
#include "llama-model.h"
#include "llama-moe-protected-cache.h"
#include <cstdlib>
#include <map>

// Shared prefill banks and decode windows, grouped by family and quantization.
class llama_moe_tensor_loader {
public:
    llama_moe_tensor_loader(llama_model_base & model, llama_model_loader & ml, std::vector<llama_layer> * visits = nullptr);
    ggml_tensor * create(const LLM_TN_IMPL & name, const std::initializer_list<int64_t> & dims, int flags);
    void create_gate_up(llama_layer & layer, int il, int64_t n_ff_exp, int flags);
    void finish();
private:
    llama_model_base & model;
    llama_model_loader & ml;
    const LLM_TN tn;
    std::vector<llama_layer> & slot_layers;
    const bool shared_prefill;
    int64_t dec_c, k_pf, prefill_cap;
    bool dec_enabled;
    std::vector<int32_t> layer_c;
    std::vector<int> decode_owner;
    std::vector<int64_t> decode_width;
    std::map<std::pair<ggml_type, size_t>, std::vector<int>> groups[4];
    std::map<std::string, int64_t> group_slots;
    int64_t width_of(int il) const {
        if (!dec_enabled || il < 0 || il >= (int) layer_c.size()) return 0;
        const char * unified = std::getenv("LLAMA_MOE_PREFETCH_UNIFIED");
        // The protected tier needs a recent group plus at least one protected slot. The
        // recent group is the configured decode window plus the prefetch staging slots;
        // it is no longer tied to the 12 + 3 presets, so tuning can move both.
        const bool protected_cache = llm_arch_supports_les(model.arch) &&
            std::getenv("LLAMA_LES_DECODE_BANK") && !(unified && *unified == '0');
        const int64_t recent = layer_c[il] + k_pf;
        if (!protected_cache) return recent;
        const int maximum = int(std::min<int64_t>({prefill_cap, model.hparams.n_expert, 1024}) - recent);
        if (maximum < 0) {
            throw std::invalid_argument(
                "decode window + prefetch depth exceeds the per-layer expert capacity");
        }
        const int protected_slots = les_parse_protected_slots(std::getenv("LLAMA_MOE_PROTECTED_SLOTS"), maximum);
        return recent + protected_slots;
    }
    int64_t slots_for(const LLM_TN_IMPL & name) const {
        const auto it = group_slots.find(name.str());
        return it == group_slots.end() ? prefill_cap : it->second;
    }
};
