#include "speculative.h"
#include "dflash2-selector.h"

#include <string>

int main() {
    const auto type = common_speculative_type_from_name("draft-dflash2");
    if (type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) return 1;
    if (common_speculative_type_to_str(type) != "draft-dflash2") return 2;
    const auto types = common_speculative_types_from_names({"draft-dflash2"});
    if (types.size() != 1 || types[0] != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) return 3;

    // Two synthetic rows verify that each transition matrix is indexed by
    // the previous row's selected candidate and that p_min uses its softmax.
    const float first[]  = {100, 200, 0, 2, -1, -1, -1, -1, -1, -1};
    const float second[] = {300, 400, -1, -1, 3, 0, 0, 3, -1, -1};
    int32_t predecessor = 0;
    if (!common_dflash2_selector_step(first, 2, predecessor, 0.8f) || predecessor != 1) return 4;
    if (!common_dflash2_selector_step(second, 2, predecessor, 0.8f) || predecessor != 0) return 5;
    const float uncertain[] = {500, 600, 0, 0, -1, -1, -1, -1, -1, -1};
    predecessor = 0;
    if (common_dflash2_selector_step(uncertain, 2, predecessor, 0.6f)) return 6;
    return 0;
}
