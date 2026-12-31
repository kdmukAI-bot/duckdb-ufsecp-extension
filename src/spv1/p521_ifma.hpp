// Eight rows of P-521 with AVX512-IFMA. Eleven 48-bit limbs give 2^528 = 128 mod p.
#pragma once

struct VecP {
	using Limb = __m512i;
	struct Wide { Limb lo, hi; };
	static constexpr int N = 11, B = 48, BYTES = 66;
	static constexpr bool A_IS_MINUS_3 = true, HAS_ENDOMORPHISM = false, PACKS_PARITY = true;
	Limb v[N];
	static Limb mask() { return _mm512_set1_epi64((1LL << B) - 1); }
	static Limb maddlo(Limb a, Limb b, Limb c) { return _mm512_madd52lo_epu64(a, b, c); }
	static Limb maddhi(Limb a, Limb b, Limb c) { return _mm512_madd52hi_epu64(a, b, c); }
	static VecP zero() {
		VecP r;
		for (int i = 0; i < N; i++) r.v[i] = _mm512_setzero_si512();
		return r;
	}
	static VecP one() {
		VecP r = zero();
		r.v[0] = _mm512_set1_epi64(1);
		return r;
	}
	static VecP weak(const Limb *t) {
		VecP r;
		r.v[0] = _mm512_add_epi64(_mm512_and_si512(t[0], mask()),
			_mm512_slli_epi64(_mm512_srli_epi64(t[N - 1], B), 7));
		for (int i = 1; i < N; i++)
			r.v[i] = _mm512_add_epi64(_mm512_and_si512(t[i], mask()), _mm512_srli_epi64(t[i - 1], B));
		return r;
	}
	static Wide column(Limb lo, Limb hi, Limb hlo, Limb hhi) {
		// IFMA splits each product at bit 52. The high half therefore contributes 16*hi
		// to the next 48-bit column. Fold the upper convolution with a factor of 128.
		return {_mm512_add_epi64(lo, _mm512_slli_epi64(hlo, 7)),
			_mm512_add_epi64(_mm512_slli_epi64(hi, 4), _mm512_slli_epi64(hhi, 11))};
	}
	static VecP reduce(const Wide *c) {
		VecP r;
		Limb carry = _mm512_setzero_si512();
		for (int i = 0; i < N; i++) {
			Limb acc = _mm512_add_epi64(c[i].lo, carry);
			r.v[i] = _mm512_and_si512(acc, mask());
			carry = _mm512_add_epi64(_mm512_srli_epi64(acc, B), c[i].hi);
		}
		Limb low = _mm512_add_epi64(r.v[0], _mm512_slli_epi64(carry, 7));
		r.v[0] = _mm512_and_si512(low, mask());
		r.v[1] = _mm512_add_epi64(r.v[1], _mm512_srli_epi64(low, B));
		return r;
	}
	__attribute__((noinline)) static VecP mul(const VecP &a, const VecP &b) {
		Wide c[N];
#pragma GCC unroll 11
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
			c[k] = column(lo, hi, hlo, hhi);
		}
		return reduce(c);
	}
	__attribute__((noinline)) static VecP sqr(const VecP &a) {
		Wide c[N];
#pragma GCC unroll 11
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
			c[k] = column(lo, hi, hlo, hhi);
		}
		return reduce(c);
	}
	static VecP add(const VecP &a, const VecP &b) {
		Limb t[N];
		for (int i = 0; i < N; i++) t[i] = _mm512_add_epi64(a.v[i], b.v[i]);
		return weak(t);
	}
	static VecP sub(const VecP &a, const VecP &b) {
		// Add 256p = 2 * (2^528 - 128), whose unnormalized base-2^48 digits are below.
		Limb t[N];
		t[0] = _mm512_sub_epi64(_mm512_add_epi64(a.v[0], _mm512_set1_epi64(2 * ((1LL << B) - 128))), b.v[0]);
		for (int i = 1; i < N; i++)
			t[i] = _mm512_sub_epi64(_mm512_add_epi64(a.v[i], _mm512_set1_epi64(2 * ((1LL << B) - 1))), b.v[i]);
		return weak(t);
	}
	template <int K> static VecP times(const VecP &a) {
		Limb t[N];
		for (int i = 0; i < N; i++) {
			Limb x = a.v[i];
			for (int j = 1; j < K; j++) x = _mm512_add_epi64(x, a.v[i]);
			t[i] = x;
		}
		return weak(t);
	}
	static VecP times_beta(const VecP &a) { return a; }
};

struct VecLadder {
	const Plan *plan;
	Arr<FieldP> tx, ty, x, y, z;
	uint32_t n;
	static uint32_t at_most(uint32_t a, uint32_t b) { return a < b ? a : b; }
	static VecP load(const Arr<FieldP> &a, uint32_t base, uint32_t rows) {
		VecP r;
		uint32_t row = base % rows, start = base - row, index[8];
		for (int l = 0; l < 8; l++) index[l] = start + at_most(row + l, rows - 1);
		uint64_t t[8][VecP::N];
		for (int l = 0; l < 8; l++) {
			constexpr uint64_t M58 = (1ULL << 58) - 1;
			uint64_t p[FieldP::N];
			unsigned __int128 carry = 0;
			for (int j = 0; j < FieldP::N; j++) {
				carry += a.p[j * a.stride + index[l]];
				p[j] = uint64_t(carry) & M58;
				carry >>= 58;
			}
			p[0] += 2 * uint64_t(carry);
			for (int round = 0; round < 2; round++) {
				uint64_t c = 0;
				for (int j = 0; j < FieldP::N; j++) {
					uint64_t v = p[j] + c;
					p[j] = v & M58;
					c = v >> 58;
				}
				p[0] += 2 * c;
			}
			for (int k = 0; k < VecP::N; k++) {
				int bit = k * VecP::B, j = bit / 58, shift = bit % 58;
				unsigned __int128 v = p[j] >> shift;
				if (shift && j + 1 < FieldP::N) v |= (unsigned __int128)p[j + 1] << (58 - shift);
				t[l][k] = uint64_t(v) & ((1ULL << VecP::B) - 1);
			}
		}
		for (int k = 0; k < VecP::N; k++)
			r.v[k] = _mm512_set_epi64(t[7][k], t[6][k], t[5][k], t[4][k], t[3][k], t[2][k], t[1][k], t[0][k]);
		return r;
	}
	static Aff<VecP> entry(const Arr<FieldP> &tx, const Arr<FieldP> &ty, uint32_t base, uint32_t rows, int digit) {
		int e = (digit < 0 ? -digit : digit) >> 1;
		Aff<VecP> p = {load(tx, base + e * rows, rows), load(ty, base + e * rows, rows)};
		if (digit < 0) p.y = VecP::sub(VecP::zero(), p.y);
		return p;
	}
	static void store(const Arr<FieldP> &a, uint32_t base, const VecP &r) {
		constexpr uint64_t M48 = (1ULL << 48) - 1, M58 = (1ULL << 58) - 1;
		uint64_t t[8][VecP::N];
		for (int k = 0; k < VecP::N; k++) {
			alignas(64) uint64_t lane[8];
			_mm512_store_si512((__m512i *)lane, r.v[k]);
			for (int l = 0; l < 8; l++) t[l][k] = lane[l];
		}
		for (int l = 0; l < 8; l++) {
			// Carry fully, then fold above bit 521, so the 58-bit store loses no high
			// bits.
			for (int round = 0; round < 3; round++) {
				uint64_t carry = 0;
				for (int k = 0; k < VecP::N; k++) {
					uint64_t v = t[l][k] + carry;
					t[l][k] = v & M48;
					carry = v >> 48;
				}
				t[l][0] += 128 * carry;
				uint64_t high = t[l][10] >> 41;
				t[l][10] &= (1ULL << 41) - 1;
				t[l][0] += high;
			}
			uint32_t index = at_most(base + l, uint32_t(a.stride - 1));
			for (int j = 0; j < FieldP::N; j++) {
				int bit = j * 58, k = bit / 48, shift = bit % 48;
				unsigned __int128 v = t[l][k] >> shift;
				// Add rather than OR: a final loose limb may overlap its neighbor.
				if (k + 1 < VecP::N) v += (unsigned __int128)t[l][k + 1] << (48 - shift);
				if (shift + 58 > 96 && k + 2 < VecP::N) v += (unsigned __int128)t[l][k + 2] << (96 - shift);
				a.p[j * a.stride + index] = uint64_t(v) & M58;
			}
		}
	}
	static void step(Jac<VecP> &r, bool &started, const Aff<VecP> &p) {
		r = started ? madd(r, p) : to_jac(p);
		started = true;
	}
	void operator()(uint32_t group) const {
		uint32_t base = 8 * group;
		Jac<VecP> r = {VecP::zero(), VecP::one(), VecP::zero()};
		bool started = false;
		for (int bit = DIGITS_P - 1; bit >= 0; bit--) {
			if (started) r = dbl(r);
			if (int d = plan->digits_p[bit]) step(r, started, entry(tx, ty, base, n, d));
		}
		store(x, base, r.x);
		store(y, base, r.y);
		store(z, base, r.z);
	}
};
