// Eight rows of P-521 in 64-bit AVX-512 lanes, with 29-bit limbs and 32x32 -> 64
// products. Included in p521_avx512.cpp after FieldP; vpmuludq reads the low 32 bits of
// each lane.
#pragma once

struct VecP {
	using Limb = __m512i;
	using Wide = __m512i;
	static constexpr int N = 18, B = 29, BYTES = 66;
	static constexpr bool A_IS_MINUS_3 = true, HAS_ENDOMORPHISM = false, PACKS_PARITY = true;
	Limb v[N];
	static Limb mask() { return _mm512_set1_epi64((1LL << B) - 1); }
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
			_mm512_slli_epi64(_mm512_srli_epi64(t[N - 1], B), 1));
		for (int i = 1; i < N; i++)
			r.v[i] = _mm512_add_epi64(_mm512_and_si512(t[i], mask()), _mm512_srli_epi64(t[i - 1], B));
		return r;
	}
	static VecP reduce(const Wide *c) {
		VecP r;
		Wide acc = _mm512_setzero_si512();
		for (int i = 0; i < N; i++) {
			acc = _mm512_add_epi64(acc, c[i]);
			r.v[i] = _mm512_and_si512(acc, mask());
			acc = _mm512_srli_epi64(acc, B);
		}
		Wide low = _mm512_add_epi64(r.v[0], _mm512_slli_epi64(acc, 1));
		r.v[0] = _mm512_and_si512(low, mask());
		r.v[1] = _mm512_add_epi64(r.v[1], _mm512_srli_epi64(low, B));
		return r;
	}
	__attribute__((noinline)) static VecP mul(const VecP &a, const VecP &b) {
		Wide c[N];
		for (int k = 0; k < N; k++) {
			Wide lo = _mm512_setzero_si512(), hi = lo;
			for (int i = 0; i <= k; i++)
				lo = _mm512_add_epi64(lo, _mm512_mul_epu32(a.v[i], b.v[k - i]));
			for (int i = k + 1; i < N; i++)
				hi = _mm512_add_epi64(hi, _mm512_mul_epu32(a.v[i], b.v[k + N - i]));
			c[k] = _mm512_add_epi64(lo, _mm512_slli_epi64(hi, 1));
		}
		return reduce(c);
	}
	__attribute__((noinline)) static VecP sqr(const VecP &a) {
		Wide c[N];
		for (int k = 0; k < N; k++) {
			Wide lo = _mm512_setzero_si512(), hi = lo;
			for (int i = 0; 2 * i < k; i++)
				lo = _mm512_add_epi64(lo, _mm512_mul_epu32(a.v[i], a.v[k - i]));
			for (int i = k + 1; 2 * i < k + N; i++)
				hi = _mm512_add_epi64(hi, _mm512_mul_epu32(a.v[i], a.v[k + N - i]));
			lo = _mm512_slli_epi64(lo, 1);
			hi = _mm512_slli_epi64(hi, 1);
			if (k % 2 == 0) lo = _mm512_add_epi64(lo, _mm512_mul_epu32(a.v[k / 2], a.v[k / 2]));
			if ((k + N) % 2 == 0) hi = _mm512_add_epi64(hi, _mm512_mul_epu32(a.v[(k + N) / 2], a.v[(k + N) / 2]));
			c[k] = _mm512_add_epi64(lo, _mm512_slli_epi64(hi, 1));
		}
		return reduce(c);
	}
	static VecP add(const VecP &a, const VecP &b) {
		Limb t[N];
		for (int i = 0; i < N; i++) t[i] = _mm512_add_epi64(a.v[i], b.v[i]);
		return weak(t);
	}
	static VecP sub(const VecP &a, const VecP &b) {
		Limb t[N];
		t[0] = _mm512_sub_epi64(_mm512_add_epi64(a.v[0], _mm512_set1_epi64(2 * ((1LL << B) - 1) - 2)), b.v[0]);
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
	// Keep host.cpp's scalar functions out of this AVX-512 translation unit: the linker
	// could otherwise select an AVX-512 copy for callers on machines without AVX-512.
	static uint32_t at_most(uint32_t a, uint32_t b) { return a < b ? a : b; }
	static VecP load(const Arr<FieldP> &a, uint32_t base, uint32_t rows) {
		VecP r;
		uint32_t row = base % rows, start = base - row, i[8];
		for (int l = 0; l < 8; l++) i[l] = start + at_most(row + l, rows - 1);
		for (int j = 0; j < FieldP::N; j++) {
			const FieldP::Limb *p = a.p + j * a.stride;
			VecP::Limb x = _mm512_set_epi64(p[i[7]], p[i[6]], p[i[5]], p[i[4]], p[i[3]], p[i[2]], p[i[1]], p[i[0]]);
			r.v[2 * j] = _mm512_and_si512(x, VecP::mask());
			r.v[2 * j + 1] = _mm512_srli_epi64(x, 29);
		}
		return r;
	}
	static Aff<VecP> entry(const Arr<FieldP> &tx, const Arr<FieldP> &ty, uint32_t base, uint32_t rows, int digit) {
		int e = (digit < 0 ? -digit : digit) >> 1;
		Aff<VecP> p = {load(tx, base + e * rows, rows), load(ty, base + e * rows, rows)};
		if (digit < 0) p.y = VecP::sub(VecP::zero(), p.y);
		return p;
	}
	static void store(const Arr<FieldP> &a, uint32_t base, const VecP &r) {
		constexpr int N = FieldP::N, B = FieldP::B;
		constexpr uint64_t M = FieldP::M;
		alignas(64) uint64_t lane[8];
		uint64_t packed[8][N];
		for (int j = 0; j < N; j++) {
			_mm512_store_si512((__m512i *)lane, r.v[2 * j]);
			for (int l = 0; l < 8; l++) packed[l][j] = lane[l];
			_mm512_store_si512((__m512i *)lane, r.v[2 * j + 1]);
			for (int l = 0; l < 8; l++) packed[l][j] += lane[l] << 29;
		}
		for (int l = 0; l < 8; l++) {
			const uint64_t *t = packed[l];
			uint32_t i = at_most(base + l, uint32_t(a.stride - 1));
			a.p[i] = (t[0] & M) + 2 * (t[N - 1] >> B);
			for (int j = 1; j < N; j++) a.p[j * a.stride + i] = (t[j] & M) + (t[j - 1] >> B);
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
