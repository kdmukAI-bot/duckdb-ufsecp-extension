// Eight-row AVX-512 P-521 ladder. It has a translation unit of its own, so the rest of
// the host stays portable. The caller checks __builtin_cpu_supports("avx512f") before
// entering it.
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#include "scan.hpp"

namespace spv1 {

using FieldP = P521Field<LimbsCpu>;
// Each SIMD header has a VecP with the same name. Keep its out-of-line symbols local to
// this TU.
namespace {
#include "p521_vec8.hpp"
}

void ladder_p_avx512(const Plan *plan, uint64_t *tx, uint64_t *ty, size_t table_stride, uint64_t *x, uint64_t *y,
                     uint64_t *z, size_t stride, uint32_t n) {
	VecLadder body {plan, {tx, table_stride}, {ty, table_stride}, {x, stride}, {y, stride}, {z, stride}, n};
	for (uint32_t i = 0; i < (n + 7) / 8; i++)
		body(i);
}

} // namespace spv1
