#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

// Consume one DFlash2 packed selector row.  The first top_k floats are token
// IDs; the remainder is a row-major top_k x top_k transition score matrix.
inline bool common_dflash2_selector_step(const float * row, int32_t top_k,
        int32_t & predecessor, float p_min = 0.0f) {
    const float * scores = row + top_k + (size_t) predecessor * top_k;
    const float * best = std::max_element(scores, scores + top_k);
    predecessor = (int32_t) (best - scores);
    if (p_min <= 0.0f) return true;

    float sum = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
        sum += std::exp(scores[k] - *best);
    }
    return 1.0f / sum >= p_min;
}
