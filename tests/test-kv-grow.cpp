#include "llama-kv-cache.h"
#include "llama-model.h"
#include "ggml-backend.h"
#include <cstdlib>
#include <stdexcept>
#include <vector>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("KV growth self-check failed");
}

int main() {
    setenv("LLAMA_KV_GROW", "1", 1);
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    auto & hp = model->hparams;
    hp = llama_hparams{};
    hp.n_layer = 1;
    hp.n_embd = 32;
    hp.n_head_arr.fill(1);
    hp.n_head_kv_arr.fill(1);
    hp.n_embd_head_k_full = hp.n_embd_head_v_full = 32;
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_Q8_0 }) {
        llama_kv_cache cache(*model, hp, type, type, false, false, true,
                8192, 1, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr);
        check(cache.get_size() == 2048);
        llama_kv_cache::slot_info slot;
        slot.s0 = slot.s1 = 0;
        slot.resize(1);
        slot.strm = {0};
        slot.idxs[0] = {0};
        ggml_init_params params = { 32*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        auto * k = cache.get_k(ctx.get(), 0, 2048, slot);
        auto * v = cache.get_v(ctx.get(), 0, 2048, slot);
        std::vector<uint8_t> original(ggml_nbytes(k), 0x3f);
        ggml_backend_tensor_set(k, original.data(), 0, original.size());
        ggml_backend_tensor_set(v, original.data(), 0, original.size());
        for (uint32_t needed : {2049u, 4097u}) {
            check(cache.ensure_capacity(needed));
            check(cache.get_size() == (needed == 2049 ? 4096 : 8192));
            for (auto * tensor : {cache.get_k(ctx.get(), 0, cache.get_size(), slot),
                                 cache.get_v(ctx.get(), 0, cache.get_size(), slot)}) {
                std::vector<uint8_t> actual(ggml_nbytes(tensor));
                ggml_backend_tensor_get(tensor, actual.data(), 0, actual.size());
                for (size_t i = 0; i < actual.size(); ++i) {
                    check(actual[i] == (i < original.size() ? 0x3f : 0));
                }
            }
        }
        check(!cache.ensure_capacity(8193));
        check(cache.get_size() == 8192);
        cache.clear(true);
        auto * zero = cache.get_k(ctx.get(), 0, 8192, slot);
        std::vector<uint8_t> cleared(ggml_nbytes(zero), 1);
        ggml_backend_tensor_get(zero, cleared.data(), 0, cleared.size());
        for (uint8_t b : cleared) check(b == 0);
    }
    llama_kv_cache eager(*model, hp, GGML_TYPE_F32, GGML_TYPE_F32, true, false, true,
            8192, 1, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr);
    check(eager.get_size() == 8192);

    // Compact relative positions: query positions and one position per occupied KV cell.
    llama_kv_cache cache(*model, hp, GGML_TYPE_F32, GGML_TYPE_F32, false, false, true,
            8192, 1, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr);
    llama_kv_cache::slot_info sinfo;
    sinfo.s0 = sinfo.s1 = 0;
    sinfo.resize(1);
    sinfo.strm = {0};
    sinfo.idxs[0] = {0, 1, 2};
    std::vector<llama_pos> positions = {10, 11, 12};
    std::vector<int32_t> n_seq_id = {1, 1, 1};
    llama_seq_id seq = 0;
    std::vector<llama_seq_id *> seq_ids = {&seq, &seq, &seq};
    llama_ubatch ubatch{};
    ubatch.n_tokens = ubatch.n_seq_tokens = ubatch.n_seqs = ubatch.n_seqs_unq = 3;
    ubatch.n_pos = 1;
    ubatch.pos = positions.data();
    ubatch.n_seq_id = n_seq_id.data();
    ubatch.seq_id = seq_ids.data();
    cache.apply_ubatch(sinfo, ubatch);
    ggml_init_params tensors = { 16*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr tensor_ctx(ggml_init(tensors));
    auto * q = ggml_new_tensor_1d(tensor_ctx.get(), GGML_TYPE_F32, ubatch.n_tokens);
    auto * k = ggml_new_tensor_1d(tensor_ctx.get(), GGML_TYPE_F32, 8);
    ggml_backend_buffer_ptr q_buf(ggml_backend_alloc_ctx_tensors_from_buft(tensor_ctx.get(), ggml_backend_cpu_buffer_type()));
    check(q_buf != nullptr);
    cache.set_input_relative_pos_compact(q, k, &ubatch);
    const auto * q_data = static_cast<const float *>(q->data);
    const auto * k_data = static_cast<const float *>(k->data);
    for (int i = 0; i < 3; ++i) {
        check(q_data[i] == float(positions[i]));
        check(k_data[i] == float(positions[i]));
    }
    for (int i = 3; i < 8; ++i) {
        check(k_data[i] < -1.0e5f);
    }

    // A configured growth step trades copies for a smaller transient peak. The
    // doubling default above stays the reference behavior.
    setenv("LLAMA_KV_GROW_STEP", "512", 1);
    llama_kv_cache stepped(*model, hp, GGML_TYPE_F32, GGML_TYPE_F32, false, false, true,
            8192, 1, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr);
    check(stepped.get_size() == 2048);
    check(stepped.ensure_capacity(2049));
    check(stepped.get_size() == 2560);
    check(stepped.ensure_capacity(4097));
    check(stepped.get_size() == 4352);
    check(stepped.ensure_capacity(8193) == false);
    check(stepped.get_size() == 4352);

    // A step that is not a power of two is a minimum increment, not an alignment.
    setenv("LLAMA_KV_GROW_STEP", "768", 1);
    llama_kv_cache stepped_odd(*model, hp, GGML_TYPE_F32, GGML_TYPE_F32, false, false, true,
            8192, 1, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr);
    check(stepped_odd.get_size() == 2048);
    check(stepped_odd.ensure_capacity(2049));
    check(stepped_odd.get_size() == 2816);
    check(stepped_odd.ensure_capacity(2500));
    check(stepped_odd.get_size() == 2816);
    check(stepped_odd.ensure_capacity(2817));
    check(stepped_odd.get_size() == 3584);
    check(stepped_odd.ensure_capacity(4097));
    check(stepped_odd.get_size() == 4352);
    unsetenv("LLAMA_KV_GROW_STEP");
}
