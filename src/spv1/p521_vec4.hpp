// Four rows of P-521 in 64-bit AVX2 lanes, with 29-bit limbs and 32x32 -> 64 products.
// Included in p521_avx2.cpp after FieldP; vpmuludq reads the low 32 bits of each lane.
#pragma once

struct VecP {
	using Limb = __m256i;
	using Wide = __m256i;
	static constexpr int N = 18, B = 29, BYTES = 66;
	static constexpr bool A_IS_MINUS_3 = true, HAS_ENDOMORPHISM = false, PACKS_PARITY = true;
	Limb v[N];
	static Limb mask() { return _mm256_set1_epi64x((1LL << B) - 1); }
	static VecP zero() {
		VecP r;
		for (int i = 0; i < N; i++) r.v[i] = _mm256_setzero_si256();
		return r;
	}
	static VecP one() {
		VecP r = zero();
		r.v[0] = _mm256_set1_epi64x(1);
		return r;
	}
	static VecP weak(const Limb *t) {
		VecP r;
		r.v[0] = _mm256_add_epi64(_mm256_and_si256(t[0], mask()),
			_mm256_slli_epi64(_mm256_srli_epi64(t[N - 1], B), 1));
		for (int i = 1; i < N; i++)
			r.v[i] = _mm256_add_epi64(_mm256_and_si256(t[i], mask()), _mm256_srli_epi64(t[i - 1], B));
		return r;
	}
	static VecP reduce(const Wide *c) {
		VecP r;
		Wide acc = _mm256_setzero_si256();
		for (int i = 0; i < N; i++) {
			acc = _mm256_add_epi64(acc, c[i]);
			r.v[i] = _mm256_and_si256(acc, mask());
			acc = _mm256_srli_epi64(acc, B);
		}
		Wide low = _mm256_add_epi64(r.v[0], _mm256_slli_epi64(acc, 1));
		r.v[0] = _mm256_and_si256(low, mask());
		r.v[1] = _mm256_add_epi64(r.v[1], _mm256_srli_epi64(low, B));
		return r;
	}
	__attribute__((noinline)) static VecP mul(const VecP &a, const VecP &b) {
		Wide c[N];
		for (int k = 0; k < N; k++) {
			Wide lo = _mm256_setzero_si256(), hi = lo;
			for (int i = 0; i <= k; i++)
				lo = _mm256_add_epi64(lo, _mm256_mul_epu32(a.v[i], b.v[k - i]));
			for (int i = k + 1; i < N; i++)
				hi = _mm256_add_epi64(hi, _mm256_mul_epu32(a.v[i], b.v[k + N - i]));
			c[k] = _mm256_add_epi64(lo, _mm256_slli_epi64(hi, 1));
		}
		return reduce(c);
	}
	__attribute__((noinline)) static VecP sqr(const VecP &a) {
		Wide c[N];
		for (int k = 0; k < N; k++) {
			Wide lo = _mm256_setzero_si256(), hi = lo;
			for (int i = 0; 2 * i < k; i++)
				lo = _mm256_add_epi64(lo, _mm256_mul_epu32(a.v[i], a.v[k - i]));
			for (int i = k + 1; 2 * i < k + N; i++)
				hi = _mm256_add_epi64(hi, _mm256_mul_epu32(a.v[i], a.v[k + N - i]));
			lo = _mm256_slli_epi64(lo, 1);
			hi = _mm256_slli_epi64(hi, 1);
			if (k % 2 == 0) lo = _mm256_add_epi64(lo, _mm256_mul_epu32(a.v[k / 2], a.v[k / 2]));
			if ((k + N) % 2 == 0) hi = _mm256_add_epi64(hi, _mm256_mul_epu32(a.v[(k + N) / 2], a.v[(k + N) / 2]));
			c[k] = _mm256_add_epi64(lo, _mm256_slli_epi64(hi, 1));
		}
		return reduce(c);
	}
	static VecP add(const VecP &a, const VecP &b) {
		Limb t[N];
		for (int i = 0; i < N; i++) t[i] = _mm256_add_epi64(a.v[i], b.v[i]);
		return weak(t);
	}
	static VecP sub(const VecP &a, const VecP &b) {
		Limb t[N];
		t[0] = _mm256_sub_epi64(_mm256_add_epi64(a.v[0], _mm256_set1_epi64x(2 * ((1LL << B) - 1) - 2)), b.v[0]);
		for (int i = 1; i < N; i++)
			t[i] = _mm256_sub_epi64(_mm256_add_epi64(a.v[i], _mm256_set1_epi64x(2 * ((1LL << B) - 1))), b.v[i]);
		return weak(t);
	}
	template <int K> static VecP times(const VecP &a) {
		Limb t[N];
		for (int i = 0; i < N; i++) {
			Limb x = a.v[i];
			for (int j = 1; j < K; j++) x = _mm256_add_epi64(x, a.v[i]);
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
	// This file is compiled with -mavx2, so it calls no function that host.cpp also compiles,
	// such as std::min or FieldP::weak. If such a function were emitted out of line here, the
	// linker could keep this AVX2 copy for every caller, and a CPU without AVX2 would crash.
	static uint32_t at_most(uint32_t a, uint32_t b) {
		return a < b ? a : b;
	}
	static VecP load(const Arr<FieldP> &a, uint32_t base, uint32_t rows) {
		VecP r;
		uint32_t row = base % rows, start = base - row;
		uint32_t i0 = base, i1 = start + at_most(row + 1, rows - 1),
			i2 = start + at_most(row + 2, rows - 1), i3 = start + at_most(row + 3, rows - 1);
		for (int j = 0; j < FieldP::N; j++) {
			const FieldP::Limb *p = a.p + j * a.stride;
			VecP::Limb x = _mm256_set_epi64x(p[i3], p[i2], p[i1], p[i0]);
			r.v[2 * j] = _mm256_and_si256(x, VecP::mask());
			r.v[2 * j + 1] = _mm256_srli_epi64(x, 29);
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
		alignas(32) uint64_t lane[4];
		uint64_t packed[4][N];
		for (int j = 0; j < N; j++) {
			_mm256_store_si256((__m256i *)lane, r.v[2 * j]);
			for (int l = 0; l < 4; l++)
				packed[l][j] = lane[l];
			_mm256_store_si256((__m256i *)lane, r.v[2 * j + 1]);
			for (int l = 0; l < 4; l++)
				packed[l][j] += lane[l] << 29;
		}
		// Loose 29-bit limbs can overlap when joined into 58-bit limbs. Add them exactly, then
		// carry once, as FieldP::weak does, so that the scalar field's loose-limb bound holds.
		// OR would lose the carry.
		for (int l = 0; l < 4; l++) {
			const uint64_t *t = packed[l];
			uint32_t i = at_most(base + l, uint32_t(a.stride - 1));
			a.p[i] = (t[0] & M) + 2 * (t[N - 1] >> B);
			for (int j = 1; j < N; j++)
				a.p[j * a.stride + i] = (t[j] & M) + (t[j - 1] >> B);
		}
	}
	static void step(Jac<VecP> &r, bool &started, const Aff<VecP> &p) {
		r = started ? madd(r, p) : to_jac(p);
		started = true;
	}
	void operator()(uint32_t group) const {
		uint32_t base = 4 * group;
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
