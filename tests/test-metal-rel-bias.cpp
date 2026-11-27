// Numerical parity for the compact relative-bias Flash Attention path.
//
// The compact path passes compact query/KV positions and lets the Metal kernel
// look up the projected bias. The reference path materializes the same bias in a
// dense per-head mask on the host. Both run on Metal and must agree.
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// Optional sources of the tiled/vector Metal Flash Attention kernel. Keep in
// sync with ggml/src/ggml-metal/ggml-metal-impl.h.
enum {
    GGML_METAL_FA_REL_TABLE = 5,
    GGML_METAL_FA_REL_POS   = 6,
    GGML_METAL_FA_REL_KPOS  = 7,
};

static uint32_t rng_state = 12345;

static float sample() {
    rng_state = rng_state*1664525u + 1013904223u;
    return (float(rng_state >> 8) / 8388608.0f) - 1.0f;
}

static bool run_case(int64_t nq, int64_t nkv, int64_t nh, int64_t n_rel) {
    constexpr int64_t dk = 64;

    ggml_init_params params = { 32*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dk, nq, nh, 1);
    ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dk, nkv, nh, 1);
    ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dk, nkv, nh, 1);
    ggml_tensor * mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nkv, nq, 1, 1);
    ggml_tensor * table = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_rel, nh, nq);
    ggml_tensor * qpos  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nq);
    ggml_tensor * kpos  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nkv);
    // Flash Attention masks are [n_kv, n_queries, n_heads, 1].
    ggml_tensor * dense = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nkv, nq, nh, 1);

    ggml_tensor * out_ref = ggml_flash_attn_ext(ctx, q, k, v, dense, 1.0f/std::sqrt(float(dk)), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(out_ref, GGML_PREC_F32);
    ggml_set_name(out_ref, "out_ref");

    ggml_tensor * out_rel = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f/std::sqrt(float(dk)), 0.0f, 0.0f);
    out_rel->src[GGML_METAL_FA_REL_TABLE] = table;
    out_rel->src[GGML_METAL_FA_REL_POS]   = qpos;
    out_rel->src[GGML_METAL_FA_REL_KPOS]  = kpos;
    ggml_flash_attn_ext_set_prec(out_rel, GGML_PREC_F32);
    ggml_set_name(out_rel, "out_rel");

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out_ref);
    ggml_build_forward_expand(graph, out_rel);

    ggml_backend_t backend = ggml_backend_init_by_name("MTL0", nullptr);
    if (!backend) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float>    hq(dk*nq*nh);
    std::vector<ggml_fp16_t> hk(dk*nkv*nh), hv(dk*nkv*nh), hmask(nkv*nq);
    std::vector<float>    htable(n_rel*nh*nq), hqpos(nq), hkpos(nkv);

    for (auto & x : hq)     x = 2.0f*sample();
    for (auto & x : hk)     x = ggml_fp32_to_fp16(2.0f*sample());
    for (auto & x : hv)     x = ggml_fp32_to_fp16(2.0f*sample());
    for (auto & x : htable) x = 2.0f*sample();
    for (int64_t i = 0; i < nq;  ++i) hqpos[i] = float(100 + i*7);
    for (int64_t i = 0; i < nkv; ++i) hkpos[i] = float(100 + i*3);

    // Causal mask in half precision, exactly what the compact kernel receives.
    for (int64_t iq = 0; iq < nq; ++iq) {
        for (int64_t ik = 0; ik < nkv; ++ik) {
            const bool visible = ik <= iq * (nkv/nq) + (nkv/nq - 1);
            hmask[iq*nkv + ik] = visible ? ggml_fp32_to_fp16(0.0f) : ggml_fp32_to_fp16(-INFINITY);
        }
    }

    // Reference: add the projected bias to every visible (key, head, query) cell.
    std::vector<ggml_fp16_t> hdense(nkv*nq*nh);
    for (int64_t ih = 0; ih < nh; ++ih) {
        for (int64_t iq = 0; iq < nq; ++iq) {
            const float * row = htable.data() + (iq*nh + ih)*n_rel;
            for (int64_t ik = 0; ik < nkv; ++ik) {
                const float m = ggml_fp16_to_fp32(hmask[iq*nkv + ik]);
                const int distance = int(hqpos[iq] - hkpos[ik]);
                const int pos = (distance < 0 || distance >= n_rel - 1) ? int(n_rel - 1) : distance;
                hdense[(ih*nq + iq)*nkv + ik] = ggml_fp32_to_fp16(m + row[pos]);
            }
        }
    }

    ggml_backend_tensor_set(q,     hq.data(),     0, ggml_nbytes(q));
    ggml_backend_tensor_set(k,     hk.data(),     0, ggml_nbytes(k));
    ggml_backend_tensor_set(v,     hv.data(),     0, ggml_nbytes(v));
    ggml_backend_tensor_set(mask,  hmask.data(),  0, ggml_nbytes(mask));
    ggml_backend_tensor_set(table, htable.data(), 0, ggml_nbytes(table));
    ggml_backend_tensor_set(qpos,  hqpos.data(),  0, ggml_nbytes(qpos));
    ggml_backend_tensor_set(kpos,  hkpos.data(),  0, ggml_nbytes(kpos));
    ggml_backend_tensor_set(dense, hdense.data(), 0, ggml_nbytes(dense));

    const bool ok_compute = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;

    std::vector<float> ref(ggml_nelements(out_ref)), got(ggml_nelements(out_rel));
    if (ok_compute) {
        ggml_backend_tensor_get(out_ref, ref.data(), 0, ggml_nbytes(out_ref));
        ggml_backend_tensor_get(out_rel, got.data(), 0, ggml_nbytes(out_rel));
    }

    double max_abs = 0.0;
    double max_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_abs = std::max(max_abs, double(std::fabs(got[i] - ref[i])));
        max_ref = std::max(max_ref, double(std::fabs(ref[i])));
    }

    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);

    if (!ok_compute) {
        std::fprintf(stderr, "FAIL nq=%lld nkv=%lld: compute failed\n",
                (long long) nq, (long long) nkv);
        return false;
    }
    if (max_abs > 1e-4) {
        std::fprintf(stderr, "FAIL nq=%lld nkv=%lld: max_abs=%.6g max_ref=%.6g\n",
                (long long) nq, (long long) nkv, max_abs, max_ref);
        return false;
    }
    std::printf("PASS nq=%lld nkv=%lld nh=%lld n_rel=%lld max_abs=%.3g\n",
            (long long) nq, (long long) nkv, (long long) nh, (long long) n_rel, max_abs);
    return true;
}

int main() {
    ggml_backend_load_all();
    bool ok = true;
    // Single-token decode and short prefill tails use the vector kernel.
    ok = run_case(1,  64,  4, 32) && ok;
    ok = run_case(3,  96,  4, 32) && ok;
    ok = run_case(19, 128, 8, 32) && ok;
    // 20 queries switch to the tiled kernel; compare that path too.
    ok = run_case(20, 128, 8, 32) && ok;
    return ok ? 0 : 1;
}
