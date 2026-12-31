// Eight-row AVX512-IFMA P-521 ladder, dispatched only on CPUs with IFMA.
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#include "scan.hpp"

namespace spv1 {

using FieldP = P521Field<LimbsCpu>;
// Each SIMD header has a VecP with the same name. Keep its out-of-line symbols local to
// this TU.
namespace {
#include "p521_ifma.hpp"
}

void ladder_p_ifma(const Plan *plan, uint64_t *tx, uint64_t *ty, size_t table_stride, uint64_t *x, uint64_t *y,
                   uint64_t *z, size_t stride, uint32_t n) {
	VecLadder body {plan, {tx, table_stride}, {ty, table_stride}, {x, stride}, {y, stride}, {z, stride}, n};
	for (uint32_t i = 0; i < (n + 7) / 8; i++)
		body(i);
}

} // namespace spv1
