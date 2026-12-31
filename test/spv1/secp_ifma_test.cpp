// Differential tests for the eight-row secp256k1 IFMA field and variable-point ladder.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <vector>

#include "scan.hpp"
#include <secp256k1/field.hpp>

namespace spv1 {
namespace {
#include "secp_ifma.hpp"

using Fe = secp256k1::fast::FieldElement;
struct RefField {
	using Limb = uint64_t;
	static constexpr int N = 4;
	static constexpr bool A_IS_MINUS_3 = false, HAS_ENDOMORPHISM = true, PACKS_PARITY = false;
	uint64_t v[4];
	static Fe fe(const RefField &a) { return Fe::from_limbs_raw({a.v[0], a.v[1], a.v[2], a.v[3]}); }
	static RefField from(const Fe &a) {
		auto &l = a.limbs();
		return {{l[0], l[1], l[2], l[3]}};
	}
	static RefField zero() { return {{0, 0, 0, 0}}; }
	static RefField one() { return {{1, 0, 0, 0}}; }
	static RefField mul(const RefField &a, const RefField &b) { return from(fe(a) * fe(b)); }
	static RefField sqr(const RefField &a) { return from(fe(a).square()); }
	static RefField add(const RefField &a, const RefField &b) { return from(fe(a) + fe(b)); }
	static RefField sub(const RefField &a, const RefField &b) { return from(fe(a) - fe(b)); }
	template <int K> static RefField times(const RefField &a) {
		RefField r = a;
		for (int i = 1; i < K; i++) r = add(r, a);
		return r;
	}
	static RefField times_beta(const RefField &a) {
		RefField beta = {{0xc1396c28719501eeULL, 0x9cf0497512f58995ULL,
			0x6e64479eac3434e9ULL, 0x7ae96a2b657c0710ULL}};
		return mul(a, beta);
	}
	static RefField load(const uint64_t *p, size_t stride, size_t i) {
		return {{p[i], p[stride + i], p[2 * stride + i], p[3 * stride + i]}};
	}
	static void store(const RefField &a, uint64_t *p, size_t stride, size_t i) {
		for (int j = 0; j < 4; j++) p[j * stride + i] = a.v[j];
	}
};

uint64_t rng_state = 0x4f1bbcdc12345678ULL;
uint64_t random64() {
	uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}
Fe fe_from_limbs(uint64_t a, uint64_t b, uint64_t c, uint64_t d) { return Fe::from_limbs({a, b, c, d}); }
Fe random_fe() { return fe_from_limbs(random64(), random64(), random64(), random64()); }
void fail(const char *what, int test, int lane) {
	std::fprintf(stderr, "secp IFMA mismatch: %s, test %d, lane %d\n", what, test, lane);
	std::exit(1);
}
template <class F> void put(const Arr<F> &a, int lane, const Fe &f) {
	auto &v = f.limbs();
	for (int j = 0; j < 4; j++) a.p[j * a.stride + lane] = v[j];
}
template <class F> Fe get(const Arr<F> &a, int lane) {
	return fe_from_limbs(a.p[lane], a.p[a.stride + lane], a.p[2 * a.stride + lane], a.p[3 * a.stride + lane]);
}

void field_tests() {
	std::vector<Fe> fixed = {
		Fe::zero(), Fe::one(), Fe::from_uint64(2), Fe::from_uint64(977),
		fe_from_limbs(0, 0, 0, 0x8000000000000000ULL),
		fe_from_limbs(0xfffffffffffffc2eULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL),
		fe_from_limbs(0xfffffffffffffc2fULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL),
		fe_from_limbs(~0ULL, ~0ULL, ~0ULL, ~0ULL),
	};
	for (int test = 0; test < 2000; test++) {
		std::vector<uint64_t> memory(4 * 8 * 3);
		Arr<ScalarX> aa {memory.data(), 8}, bb {memory.data() + 32, 8}, out {memory.data() + 64, 8};
		std::array<Fe, 8> a, b;
		for (int l = 0; l < 8; l++) {
			a[l] = test == 0 ? fixed[l] : random_fe();
			b[l] = test == 0 ? fixed[7 - l] : random_fe();
			put(aa, l, a[l]);
			put(bb, l, b[l]);
		}
		VecX va = VecLadder::load(aa, 0, 8), vb = VecLadder::load(bb, 0, 8);
		auto check = [&](const char *what, const VecX &v, auto ref) {
			VecLadder::store(out, 0, v);
			for (int l = 0; l < 8; l++) {
				Fe want = ref(a[l], b[l]), got = get(out, l);
				if (got != want) fail(what, test, l);
			}
		};
		check("load/store", va, [](const Fe &a, const Fe &) { return a; });
		check("add", VecX::add(va, vb), [](const Fe &a, const Fe &b) { return a + b; });
		check("sub", VecX::sub(va, vb), [](const Fe &a, const Fe &b) { return a - b; });
		check("mul", VecX::mul(va, vb), [](const Fe &a, const Fe &b) { return a * b; });
		check("sqr", VecX::sqr(va), [](const Fe &a, const Fe &) { return a.square(); });
		check("times2", VecX::times<2>(va), [](const Fe &a, const Fe &) { return a + a; });
		check("times3", VecX::times<3>(va), [](const Fe &a, const Fe &) { return a + a + a; });
		check("times4", VecX::times<4>(va), [](const Fe &a, const Fe &) { return a + a + a + a; });
		check("beta", VecX::times_beta(va), [](const Fe &a, const Fe &) {
			Fe beta = fe_from_limbs(0xc1396c28719501eeULL, 0x9cf0497512f58995ULL,
				0x6e64479eac3434e9ULL, 0x7ae96a2b657c0710ULL);
			return a * beta;
		});
	}
}

void ladder_case(int test, uint32_t n, int mode) {
	std::vector<uint64_t> tx(4 * 8 * n), ty(4 * 8 * n), rx(4 * n), ry(4 * n), rz(4 * n), vx(4 * n), vy(4 * n), vz(4 * n);
	Arr<ScalarX> atx {tx.data(), n}, aty {ty.data(), n};
	Arr<RefField> rtx {tx.data(), n}, rty {ty.data(), n};
	Arr<RefField> arx {rx.data(), n}, ary {ry.data(), n}, arz {rz.data(), n};
	Arr<ScalarX> avx {vx.data(), n}, avy {vy.data(), n}, avz {vz.data(), n};
	for (uint32_t i = 0; i < 8 * n; i++) {
		Fe x = test == 0 && i < 8 ? Fe::zero() : random_fe();
		Fe y = test == 0 && i < 8 ? Fe::one() : random_fe();
		put(atx, i, x);
		put(aty, i, y);
	}
	Plan plan {};
	for (int bit = 0; bit < DIGITS_X; bit++) {
		if (mode == 0) continue;
		if (mode == 1) {
			plan.digits_x1[bit] = bit % 2 ? 0 : 15;
			plan.digits_x2[bit] = bit % 3 ? 0 : -15;
		} else {
			plan.digits_x1[bit] = random64() % 4 ? 0 : int8_t(2 * int(random64() % 16) - 15);
			plan.digits_x2[bit] = random64() % 4 ? 0 : int8_t(2 * int(random64() % 16) - 15);
		}
	}
	plan.neg_x1 = random64() & 1;
	plan.neg_x2 = random64() & 1;
	for (uint32_t i = 0; i < n; i++) Ladder<RefField> {&plan, rtx, rty, arx, ary, arz, n}(i);
	for (uint32_t group = 0; group < (n + 7) / 8; group++)
		VecLadder {&plan, atx, aty, avx, avy, avz, n}(group);
	for (uint32_t i = 0; i < n; i++) {
		if (get(arx, i) != get(avx, i)) fail("ladder X", test, i);
		if (get(ary, i) != get(avy, i)) {
			auto a = get(ary, i).limbs(), b = get(avy, i).limbs();
			std::fprintf(stderr, "n=%u ref=%016llx %016llx %016llx %016llx vec=%016llx %016llx %016llx %016llx\n", n,
				(unsigned long long)a[3], (unsigned long long)a[2], (unsigned long long)a[1], (unsigned long long)a[0],
				(unsigned long long)b[3], (unsigned long long)b[2], (unsigned long long)b[1], (unsigned long long)b[0]);
			fail("ladder Y", test, i);
		}
		if (get(arz, i) != get(avz, i)) fail("ladder Z", test, i);
	}
}

void ladder_tests() {
	int test = 0;
	for (uint32_t n = 1; n <= 33; n++) {
		ladder_case(test++, n, 0);
		ladder_case(test++, n, 1);
		for (int random = 0; random < 8; random++) ladder_case(test++, n, 2);
	}
}
} // namespace
} // namespace spv1

int main() {
	spv1::field_tests();
	spv1::ladder_tests();
	std::puts("secp256k1 IFMA: field and ladder differential tests passed (1..33 rows, edge cases, random inputs)");
}
