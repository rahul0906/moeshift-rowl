#include "ggml.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-metal/ggml-metal-impl.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_name("MTL0", nullptr);
    if (!backend) throw std::runtime_error("Metal is required");
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_Q2_0, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_NVFP4})
    for (int rows : {1, 2, 3, 4}) for (int mask = 0; mask < (rows == 1 ? 4 : 2); ++mask) {
        auto * ctx = ggml_init({1024*1024, nullptr, true});
        auto * weights = ggml_new_tensor_3d(ctx, type, 256, 4, 8);
        auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, rows);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, rows);
        auto * all_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, rows);
        auto * all = ggml_mul_mat_id(ctx, weights, input, all_ids);
        auto * graph = ggml_new_graph(ctx);
        ggml_tensor * resident = nullptr;
        ggml_tensor * missing = nullptr;
        ggml_tensor * sum = nullptr;
        // The decode graph uses signed readiness IDs for one row. The verifier
        // uses ordinary indexed multiplication with positive slot IDs.
        if (rows == 1) {
            resident = ggml_mul_mat_id(ctx, weights, input, ids);
            missing = ggml_mul_mat_id(ctx, weights, input, ids);
            resident->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_RESIDENT;
            missing->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_MISSING;
            sum = ggml_add(ctx, resident, missing);
            ggml_build_forward_expand(graph, sum);
        }
        ggml_build_forward_expand(graph, all);
        std::vector<ggml_tensor *> serial;
        for (int row = 0; row < rows; ++row) {
            auto * row_input = ggml_view_3d(ctx, input, 256, 1, 1, input->nb[1], input->nb[2], row * input->nb[2]);
            auto * row_ids = ggml_view_2d(ctx, all_ids, 2, 1, all_ids->nb[1], row * all_ids->nb[1]);
            serial.push_back(ggml_mul_mat_id(ctx, weights, row_input, row_ids));
            ggml_build_forward_expand(graph, serial.back());
        }
        auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        std::vector<float> w(256*4*8), x(256*rows), result(8*rows), phase_result(8*rows), ready(8*rows), late(8*rows), reference(8*rows);
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::sin(float(i) * 0.1f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::cos(float(i) * 0.2f);
        std::vector<uint8_t> quantized(ggml_nbytes(weights));
        ggml_quantize_chunk(type, w.data(), quantized.data(), 0, 32, 256, nullptr);
        std::vector<int32_t> slots(2*rows);
        for (int r=0; r<rows; ++r) for (int e=0; e<2; ++e)
            slots[2*r+e] = rows == 1 && (mask & (1<<e)) ? -e-1 : r*2+e;
        std::vector<int32_t> unsigned_slots(2*rows);
        for (int i = 0; i < 2*rows; ++i) unsigned_slots[i] = rows > 1 && mask == 1 ? i % 2 : i;
        ggml_backend_tensor_set(all_ids, unsigned_slots.data(), 0, ggml_nbytes(all_ids));
        ggml_backend_tensor_set(weights, quantized.data(), 0, ggml_nbytes(weights));
        ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
        ggml_backend_tensor_set(ids, slots.data(), 0, ggml_nbytes(ids));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Metal phase computation failed");
        if (rows == 1) {
            ggml_backend_tensor_get(sum, phase_result.data(), 0, ggml_nbytes(sum));
            ggml_backend_tensor_get(resident, ready.data(), 0, ggml_nbytes(resident));
            ggml_backend_tensor_get(missing, late.data(), 0, ggml_nbytes(missing));
        }
        ggml_backend_tensor_get(all, result.data(), 0, ggml_nbytes(all));
        for (int row = 0; row < rows; ++row) {
            ggml_backend_tensor_get(serial[row], reference.data() + 8 * row, 0, ggml_nbytes(serial[row]));
        }
        for (int i=0; i<8*rows; ++i) {
            const float expected = reference[i];
            const bool pending = rows == 1 && slots[i/4]<0;
            if (!(std::abs(result[i]-expected)<=1e-4f) || (rows == 1 &&
                (!(std::abs(phase_result[i]-expected)<=1e-4f) ||
                 !(std::abs(ready[i]-(pending?0:expected))<=1e-4f) ||
                 !(std::abs(late[i]-(pending?expected:0))<=1e-4f))))
                throw std::runtime_error(std::string("MoE indexed result mismatch: type=") +
                    ggml_type_name(type) + " rows=" + std::to_string(rows) + " mask=" + std::to_string(mask) +
                    " index=" + std::to_string(i) + " result=" + std::to_string(result[i]) +
                    " expected=" + std::to_string(expected) + " resident=" + std::to_string(ready[i]) +
                    " missing=" + std::to_string(late[i]) + " pending=" + std::to_string(pending));
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
}
