// Eight rows of secp256k1 with AVX512-IFMA. Five 52-bit limbs give
// 2^260 = 0x1000003D10 modulo p = 2^256 - 0x1000003D1.
#pragma once

struct VecX {
	using Limb = __m512i;
	struct Wide { Limb lo, hi; };
	static constexpr int N = 5, B = 52, BYTES = 32;
	static constexpr bool A_IS_MINUS_3 = false, HAS_ENDOMORPHISM = true, PACKS_PARITY = false;
	static constexpr uint64_t C = 0x1000003D10ULL;
	Limb v[N];
	static Limb mask() { return _mm512_set1_epi64((1LL << B) - 1); }
	static Limb maddlo(Limb a, Limb b, Limb c) { return _mm512_madd52lo_epu64(a, b, c); }
	static Limb maddhi(Limb a, Limb b, Limb c) { return _mm512_madd52hi_epu64(a, b, c); }
	static VecX zero() {
		VecX r;
		for (int i = 0; i < N; i++) r.v[i] = _mm512_setzero_si512();
		return r;
	}
	static VecX one() {
		VecX r = zero();
		r.v[0] = _mm512_set1_epi64(1);
		return r;
	}
	// a*C, split at bit 52. The high part of a is small in every use below.
	static Wide times_c(Limb a) {
		Limb alo = _mm512_and_si512(a, mask()), ahi = _mm512_srli_epi64(a, B);
		Limb lo = maddlo(_mm512_setzero_si512(), alo, _mm512_set1_epi64(C));
		Limb hi = maddhi(_mm512_setzero_si512(), alo, _mm512_set1_epi64(C));
		hi = _mm512_add_epi64(hi, _mm512_slli_epi64(ahi, 36));
		hi = _mm512_add_epi64(hi, _mm512_mul_epu32(ahi, _mm512_set1_epi64(15632)));
		return {lo, hi};
	}
	// Carry five columns and fold the columns at 2^260 and 2^312. Repetition
	// handles the small carry created by folding without scalar per-lane work.
	static VecX normalize(const Limb *in, Limb above) {
		VecX r;
		Limb t[N];
		for (int i = 0; i < N; i++) t[i] = in[i];
		Limb carry = _mm512_setzero_si512();
		for (int round = 0; round < 4; round++) {
			carry = _mm512_setzero_si512();
			for (int i = 0; i < N; i++) {
				Limb acc = _mm512_add_epi64(t[i], carry);
				r.v[i] = _mm512_and_si512(acc, mask());
				carry = _mm512_srli_epi64(acc, B);
			}
			Wide a = times_c(carry), b = times_c(above);
			for (int i = 0; i < N; i++) t[i] = r.v[i];
			t[0] = _mm512_add_epi64(t[0], a.lo);
			t[1] = _mm512_add_epi64(t[1], _mm512_add_epi64(a.hi, b.lo));
			t[2] = _mm512_add_epi64(t[2], b.hi);
			above = _mm512_setzero_si512();
		}
		return r;
	}
	static VecX weak(const Limb *t) { return normalize(t, _mm512_setzero_si512()); }
	static VecX reduce(const Wide *c, Limb above) {
		Limb t[N];
		Limb carry = _mm512_setzero_si512();
		for (int i = 0; i < N; i++) {
			Limb acc = _mm512_add_epi64(c[i].lo, carry);
			t[i] = _mm512_and_si512(acc, mask());
			carry = _mm512_add_epi64(_mm512_srli_epi64(acc, B), c[i].hi);
		}
		Wide a = times_c(carry), b = times_c(above);
		t[0] = _mm512_add_epi64(t[0], a.lo);
		t[1] = _mm512_add_epi64(t[1], _mm512_add_epi64(a.hi, b.lo));
		t[2] = _mm512_add_epi64(t[2], b.hi);
		return weak(t);
	}
	__attribute__((noinline)) static VecX mul(const VecX &a, const VecX &b) {
		Wide c[N];
		Limb above = _mm512_setzero_si512();
#pragma GCC unroll 5
		for (int k = 0; k < N; k++) {
			Limb lo = _mm512_setzero_si512(), hi = lo, hlo = lo, hhi = lo;
			for (int i = 0; i <= k; i++) {
				lo = maddlo(lo, a.v[i], b.v[k - i]);
				hi = maddhi(hi, a.v[i], b.v[k - i]);
			}
			for (int i = k + 1; i < N; i++) {
				hlo = maddlo(hlo, a.v[i], b.v[k + N - i]);
				hhi = maddhi(hhi, a.v[i], b.v[k + N - i]);
			}
			Wide a = times_c(hlo), b = times_c(hhi);
			c[k] = {_mm512_add_epi64(lo, a.lo),
				_mm512_add_epi64(_mm512_add_epi64(hi, a.hi), _mm512_add_epi64(b.lo, above))};
			above = b.hi;
		}
		return reduce(c, above);
	}
	__attribute__((noinline)) static VecX sqr(const VecX &a) {
		Wide c[N];
		Limb above = _mm512_setzero_si512();
#pragma GCC unroll 5
		for (int k = 0; k < N; k++) {
			Limb lo = _mm512_setzero_si512(), hi = lo, hlo = lo, hhi = lo;
			for (int i = 0; 2 * i < k; i++) {
				lo = maddlo(lo, a.v[i], a.v[k - i]);
				hi = maddhi(hi, a.v[i], a.v[k - i]);
			}
			for (int i = k + 1; 2 * i < k + N; i++) {
				hlo = maddlo(hlo, a.v[i], a.v[k + N - i]);
				hhi = maddhi(hhi, a.v[i], a.v[k + N - i]);
			}
			lo = _mm512_slli_epi64(lo, 1);
			hi = _mm512_slli_epi64(hi, 1);
			hlo = _mm512_slli_epi64(hlo, 1);
			hhi = _mm512_slli_epi64(hhi, 1);
			if (k % 2 == 0) {
				lo = maddlo(lo, a.v[k / 2], a.v[k / 2]);
				hi = maddhi(hi, a.v[k / 2], a.v[k / 2]);
			}
			if ((k + N) % 2 == 0) {
				hlo = maddlo(hlo, a.v[(k + N) / 2], a.v[(k + N) / 2]);
				hhi = maddhi(hhi, a.v[(k + N) / 2], a.v[(k + N) / 2]);
			}
			Wide a = times_c(hlo), b = times_c(hhi);
			c[k] = {_mm512_add_epi64(lo, a.lo),
				_mm512_add_epi64(_mm512_add_epi64(hi, a.hi), _mm512_add_epi64(b.lo, above))};
			above = b.hi;
		}
		return reduce(c, above);
	}
	static VecX add(const VecX &a, const VecX &b) {
		Limb t[N];
		for (int i = 0; i < N; i++) t[i] = _mm512_add_epi64(a.v[i], b.v[i]);
		return weak(t);
	}
	static VecX sub(const VecX &a, const VecX &b) {
		// Add 64p = 4 * (2^260 - C), whose unnormalized base-2^52 digits are below.
		Limb t[N];
		t[0] = _mm512_sub_epi64(_mm512_add_epi64(a.v[0], _mm512_set1_epi64(4 * ((1LL << B) - C))), b.v[0]);
		for (int i = 1; i < N; i++)
			t[i] = _mm512_sub_epi64(_mm512_add_epi64(a.v[i], _mm512_set1_epi64(4 * ((1LL << B) - 1))), b.v[i]);
		return weak(t);
	}
	template <int K> static VecX times(const VecX &a) {
		Limb t[N];
		for (int i = 0; i < N; i++) {
			Limb x = a.v[i];
			for (int j = 1; j < K; j++) x = _mm512_add_epi64(x, a.v[i]);
			t[i] = x;
		}
		return weak(t);
	}
	static VecX beta() {
		VecX r;
		const uint64_t l[4] = {0xc1396c28719501eeULL, 0x9cf0497512f58995ULL,
			0x6e64479eac3434e9ULL, 0x7ae96a2b657c0710ULL};
		r.v[0] = _mm512_set1_epi64(l[0] & ((1ULL << 52) - 1));
		r.v[1] = _mm512_set1_epi64((l[0] >> 52) | ((l[1] & ((1ULL << 40) - 1)) << 12));
		r.v[2] = _mm512_set1_epi64((l[1] >> 40) | ((l[2] & ((1ULL << 28) - 1)) << 24));
		r.v[3] = _mm512_set1_epi64((l[2] >> 28) | ((l[3] & 0xffff) << 36));
		r.v[4] = _mm512_set1_epi64(l[3] >> 16);
		return r;
	}
	static VecX times_beta(const VecX &a) { return mul(a, beta()); }
};

struct ScalarX {
	using Limb = uint64_t;
	static constexpr int N = 4;
};

struct VecLadder {
	const Plan *plan;
	Arr<ScalarX> tx, ty, x, y, z;
	uint32_t n;
	static uint32_t at_most(uint32_t a, uint32_t b) { return a < b ? a : b; }
	static VecX load(const Arr<ScalarX> &a, uint32_t base, uint32_t rows) {
		VecX r;
		uint32_t row = base % rows, start = base - row, index[8];
		for (int l = 0; l < 8; l++) index[l] = start + at_most(row + l, rows - 1);
		uint64_t t[8][VecX::N];
		for (int l = 0; l < 8; l++) {
			uint64_t v[4];
			for (int j = 0; j < 4; j++) v[j] = a.p[j * a.stride + index[l]];
			t[l][0] = v[0] & ((1ULL << 52) - 1);
			t[l][1] = (v[0] >> 52) | ((v[1] & ((1ULL << 40) - 1)) << 12);
			t[l][2] = (v[1] >> 40) | ((v[2] & ((1ULL << 28) - 1)) << 24);
			t[l][3] = (v[2] >> 28) | ((v[3] & 0xffff) << 36);
			t[l][4] = v[3] >> 16;
		}
		for (int k = 0; k < VecX::N; k++)
			r.v[k] = _mm512_set_epi64(t[7][k], t[6][k], t[5][k], t[4][k], t[3][k], t[2][k], t[1][k], t[0][k]);
		return r;
	}
	static Aff<VecX> entry(const Arr<ScalarX> &tx, const Arr<ScalarX> &ty, uint32_t base, uint32_t rows,
	                       int digit, bool negate, bool beta) {
		int e = (digit < 0 ? -digit : digit) >> 1;
		Aff<VecX> p = {load(tx, base + e * rows, rows), load(ty, base + e * rows, rows)};
		if ((digit < 0) != negate) p.y = VecX::sub(VecX::zero(), p.y);
		if (beta) p.x = VecX::times_beta(p.x);
		return p;
	}
	static void store(const Arr<ScalarX> &a, uint32_t base, const VecX &r) {
		uint64_t t[8][VecX::N];
		for (int k = 0; k < VecX::N; k++) {
			alignas(64) uint64_t lane[8];
			_mm512_store_si512((__m512i *)lane, r.v[k]);
			for (int l = 0; l < 8; l++) t[l][k] = lane[l];
		}
		for (int l = 0; l < 8; l++) {
			// Carry fully, then fold above bit 256 before packing the scalar layout.
			for (int round = 0; round < 4; round++) {
				uint64_t carry = 0;
				for (int k = 0; k < VecX::N; k++) {
					uint64_t v = t[l][k] + carry;
					t[l][k] = v & ((1ULL << 52) - 1);
					carry = v >> 52;
				}
				t[l][0] += carry * 0x1000003D10ULL;
				uint64_t high = t[l][4] >> 48;
				t[l][4] &= (1ULL << 48) - 1;
				t[l][0] += high * 0x1000003D1ULL;
			}
			uint64_t packed[4] = {
				t[l][0] | (t[l][1] << 52),
				(t[l][1] >> 12) | (t[l][2] << 40),
				(t[l][2] >> 24) | (t[l][3] << 28),
				(t[l][3] >> 36) | (t[l][4] << 16),
			};
			auto canonical = secp256k1::fast::FieldElement::from_limbs({packed[0], packed[1], packed[2], packed[3]}).limbs();
			uint32_t index = at_most(base + l, uint32_t(a.stride - 1));
			for (int j = 0; j < 4; j++) a.p[j * a.stride + index] = canonical[j];
		}
	}
	static void step(Jac<VecX> &r, bool &started, const Aff<VecX> &p) {
		r = started ? madd(r, p) : to_jac(p);
		started = true;
	}
	void operator()(uint32_t group) const {
		uint32_t base = 8 * group;
		Jac<VecX> r = {VecX::zero(), VecX::one(), VecX::zero()};
		bool started = false;
		for (int bit = DIGITS_X - 1; bit >= 0; bit--) {
			if (started) r = dbl(r);
			if (int d = plan->digits_x1[bit]) step(r, started, entry(tx, ty, base, n, d, plan->neg_x1, false));
			if (int d = plan->digits_x2[bit]) step(r, started, entry(tx, ty, base, n, d, plan->neg_x2, true));
		}
		store(x, base, r.x);
		store(y, base, r.y);
		store(z, base, r.z);
	}
};
