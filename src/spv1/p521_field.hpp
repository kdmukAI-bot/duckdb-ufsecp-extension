// The field of P-521, p = 2^521 - 1, for the CPU and for CUDA.
//
// An element is N limbs of B bits with N * B = 522, so 2^522 = 2 (mod p): the upper half of a
// product folds onto the lower half with a doubling. The limbs are unsaturated, and every
// column of a product fits the double-width type without a carry:
//
//   GPU: 18 limbs of 29 bits in 32-bit words, columns in 64 bits (mad.wide.u32, which has no
//        carry flag, so saturated limbs would need two instructions for each limb product)
//   CPU:  9 limbs of 58 bits in 64-bit words, columns in 128 bits
//
// Bounds. A "loose" limb is below 2^B + 2^10. A folded column sums at most 2N - 1 limb
// products (35 on the GPU, 17 on the CPU), so it stays below 35 * 2^58 * (1 + 2^-18) < 2^64.
// Every function takes loose elements and returns loose elements; only canonical() reduces
// fully.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
// In a .cu file, these run on the device only: host code lives in host.cpp
#define SPV1_HD __device__ __forceinline__
#define SPV1_HD_CALL __device__
#ifndef SPV1_MUL
// On sm_89, inlining is much faster: it removes almost all of the ladder's per-thread
// stack.
#if SPV1_CUDA_MIN_ARCH >= 80
#define SPV1_MUL __device__ __forceinline__
#else
#define SPV1_MUL __device__ __noinline__
#endif
#endif
#define SPV1_SQR SPV1_MUL
#define SPV1_UNROLL _Pragma("unroll")
#else
#define SPV1_HD inline
#define SPV1_HD_CALL inline
#define SPV1_MUL __attribute__((noinline))
#define SPV1_SQR SPV1_MUL
#define SPV1_UNROLL _Pragma("GCC unroll 18")
#endif

namespace spv1 {

struct LimbsGpu {
	using Limb = uint32_t;
	using Wide = uint64_t;
	static constexpr int N = 18;
	static constexpr int B = 29;
};

struct LimbsCpu {
	using Limb = uint64_t;
	using Wide = unsigned __int128;
	static constexpr int N = 9;
	static constexpr int B = 58;
};

template <class T>
struct P521Field {
	using Limb = typename T::Limb;
	using Wide = typename T::Wide;
	static constexpr int N = T::N;
	static constexpr int B = T::B;
	static constexpr Limb M = (Limb(1) << B) - 1;
	// The bits of 2^521 - 1 in the top limb
	static constexpr Limb TOP = (Limb(1) << (B - 1)) - 1;
	static constexpr int BYTES = 66;
	static constexpr bool A_IS_MINUS_3 = true;
	static constexpr bool HAS_ENDOMORPHISM = false;
	static constexpr bool PACKS_PARITY = true;
	static_assert(N * B == 522, "the fold rule needs 2^522 = 2");

	Limb v[N];

	SPV1_HD static P521Field zero() {
		P521Field r;
		for (int i = 0; i < N; i++)
			r.v[i] = 0;
		return r;
	}
	SPV1_HD static P521Field one() {
		P521Field r = zero();
		r.v[0] = 1;
		return r;
	}

	// One round of carries, all limbs at once. Takes limbs below 8 * 2^B, returns loose limbs.
	SPV1_HD static P521Field weak(const Limb *t) {
		P521Field r;
		r.v[0] = (t[0] & M) + 2 * (t[N - 1] >> B);
		for (int i = 1; i < N; i++)
			r.v[i] = (t[i] & M) + (t[i - 1] >> B);
		return r;
	}

	// Folded columns to loose limbs
	SPV1_HD static P521Field reduce(const Wide *c) {
		P521Field r;
		Wide acc = 0;
		for (int i = 0; i < N; i++) {
			acc += c[i];
			r.v[i] = Limb(acc) & M;
			acc >>= B;
		}
		// acc * 2^522 = 2 * acc; the limb below absorbs what is left of the carry
		Wide low = Wide(r.v[0]) + 2 * acc;
		r.v[0] = Limb(low) & M;
		r.v[1] += Limb(low >> B);
		return r;
	}

	SPV1_MUL static P521Field mul(const P521Field &a, const P521Field &b) {
		if constexpr (N == 9 && sizeof(Limb) == 8) {
			// Karatsuba on three 3-limb pieces: six products of pieces take 54 limb products,
			// where schoolbook multiplication takes 81. z1, z3, and z5 become the cross terms.
			auto product3 = [](const Limb *x, const Limb *y, Wide *out) {
				for (int i = 0; i < 5; i++)
					out[i] = 0;
				for (int i = 0; i < 3; i++)
					for (int j = 0; j < 3; j++)
						out[i + j] += Wide(x[i]) * y[j];
			};
			Limb a01[3], a12[3], a02[3], b01[3], b12[3], b02[3];
			for (int i = 0; i < 3; i++) {
				a01[i] = a.v[i] + a.v[i + 3];
				a12[i] = a.v[i + 3] + a.v[i + 6];
				a02[i] = a.v[i] + a.v[i + 6];
				b01[i] = b.v[i] + b.v[i + 3];
				b12[i] = b.v[i + 3] + b.v[i + 6];
				b02[i] = b.v[i] + b.v[i + 6];
			}
			Wide z0[5], z1[5], z2[5], z3[5], z4[5], z5[5], c[N] = {};
			product3(a.v, b.v, z0);
			product3(a01, b01, z1);
			product3(a.v + 3, b.v + 3, z2);
			product3(a12, b12, z3);
			product3(a.v + 6, b.v + 6, z4);
			product3(a02, b02, z5);
			// Interpolate directly into the folded columns instead of materializing all 17.
			for (int i = 0; i < 5; i++) {
				z1[i] -= z0[i] + z2[i];
				z3[i] -= z2[i] + z4[i];
				z5[i] -= z0[i] + z4[i];
				c[i] += z0[i] + 2 * z3[i];
				c[i + 3] += z1[i] + 2 * z4[i];
				if (i < 3)
					c[i + 6] += z2[i] + z5[i];
				else
					c[i - 3] += 2 * (z2[i] + z5[i]);
			}
			return reduce(c);
		} else {
			Wide c[N];
			SPV1_UNROLL
			for (int k = 0; k < N; k++) {
				Wide lo = 0, hi = 0;
			SPV1_UNROLL
				for (int i = 0; i <= k; i++)
					lo += Wide(a.v[i]) * b.v[k - i];
			SPV1_UNROLL
				for (int i = k + 1; i < N; i++)
					hi += Wide(a.v[i]) * b.v[k + N - i];
				c[k] = lo + 2 * hi;
			}
			return reduce(c);
		}
	}

	SPV1_SQR static P521Field sqr(const P521Field &a) {
		Wide c[N];
		SPV1_UNROLL
		for (int k = 0; k < N; k++) {
			// Pairs i < j with i + j = k or i + j = k + N, each counted twice, and the squares
			Wide lo = 0, hi = 0;
		SPV1_UNROLL
			for (int i = 0; 2 * i < k; i++)
				lo += Wide(a.v[i]) * a.v[k - i];
		SPV1_UNROLL
			for (int i = k + 1; 2 * i < k + N; i++)
				hi += Wide(a.v[i]) * a.v[k + N - i];
			lo *= 2;
			hi *= 2;
			if (k % 2 == 0)
				lo += Wide(a.v[k / 2]) * a.v[k / 2];
			if ((k + N) % 2 == 0)
				hi += Wide(a.v[(k + N) / 2]) * a.v[(k + N) / 2];
			c[k] = lo + 2 * hi;
		}
		return reduce(c);
	}

	SPV1_HD static P521Field add(const P521Field &a, const P521Field &b) {
		Limb t[N];
		for (int i = 0; i < N; i++)
			t[i] = a.v[i] + b.v[i];
		return weak(t);
	}

	// a - b + 4p, limb by limb: 4p = 2 * (2^522 - 2) has limbs 2^(B+1) - 2, the lowest less 2
	SPV1_HD static P521Field sub(const P521Field &a, const P521Field &b) {
		Limb t[N];
		t[0] = a.v[0] + (2 * M - 2) - b.v[0];
		for (int i = 1; i < N; i++)
			t[i] = a.v[i] + 2 * M - b.v[i];
		return weak(t);
	}

	// P-521 has no endomorphism; the ladder never calls this
	SPV1_HD static P521Field times_beta(const P521Field &a) {
		return a;
	}

	// K * a, for K up to 7
	template <int K>
	SPV1_HD static P521Field times(const P521Field &a) {
		static_assert(K >= 2 && K <= 7, "a limb would overflow");
		Limb t[N];
		for (int i = 0; i < N; i++)
			t[i] = a.v[i] * K;
		return weak(t);
	}

	SPV1_HD_CALL static P521Field canonical(const P521Field &a) {
		P521Field r = a;
		// Twice: the first round can leave one carry past bit 521
		for (int round = 0; round < 3; round++) {
			Limb carry = r.v[N - 1] >> (B - 1);
			r.v[N - 1] &= TOP;
			for (int i = 0; i < N; i++) {
				r.v[i] += carry;
				carry = i < N - 1 ? r.v[i] >> B : 0;
				if (i < N - 1)
					r.v[i] &= M;
			}
		}
		Limb all = r.v[N - 1] ^ TOP;
		for (int i = 0; i < N - 1; i++)
			all |= r.v[i] ^ M;
		return all == 0 ? zero() : r;
	}

	SPV1_HD static bool is_zero(const P521Field &a) {
		P521Field c = canonical(a);
		Limb any = 0;
		for (int i = 0; i < N; i++)
			any |= c.v[i];
		return any == 0;
	}

	// a^(2^n)
	SPV1_HD_CALL static P521Field sqr_n(P521Field a, int n) {
		for (int i = 0; i < n; i++)
			a = sqr(a);
		return a;
	}

	// a^(p - 2) = a^(2^521 - 3): 519 ones in binary, then 01
	SPV1_HD_CALL static P521Field inv(const P521Field &a) {
		P521Field x2 = mul(sqr(a), a);
		P521Field x3 = mul(sqr(x2), a);
		P521Field x6 = mul(sqr_n(x3, 3), x3);
		P521Field x7 = mul(sqr(x6), a);
		P521Field x8 = mul(sqr(x7), a);
		P521Field t = x8;
		for (int have = 8; have < 512; have *= 2)
			t = mul(sqr_n(t, have), t);
		t = mul(sqr_n(t, 7), x7);
		return mul(sqr_n(t, 2), a);
	}

	// a^((p + 1) / 4) = a^(2^519), a square root if a has one
	SPV1_HD_CALL static P521Field sqrt(const P521Field &a) {
		return sqr_n(a, 519);
	}

	// 66 bytes, most significant byte first. Input must be canonical.
	SPV1_HD static void to_be(const P521Field &a, uint8_t *out) {
		for (int byte = 0; byte < BYTES; byte++) {
			int bit = 8 * byte;
			int limb = bit / B, shift = bit % B;
			uint32_t value = uint32_t(a.v[limb] >> shift);
			if (shift > B - 8 && limb + 1 < N)
				value |= uint32_t(a.v[limb + 1] << (B - shift));
			out[BYTES - 1 - byte] = uint8_t(value);
		}
	}

	SPV1_HD static P521Field from_le(const uint8_t *in) {
		P521Field r = zero();
		for (int byte = 0; byte < BYTES; byte++) {
			int bit = 8 * byte;
			int limb = bit / B, shift = bit % B;
			r.v[limb] |= (Limb(in[byte]) << shift) & M;
			if (shift > B - 8 && limb + 1 < N)
				r.v[limb + 1] |= Limb(in[byte]) >> (B - shift);
		}
		return r;
	}

	SPV1_HD static bool is_odd(const P521Field &canonical_a) {
		return canonical_a.v[0] & 1;
	}

	SPV1_HD static P521Field load(const Limb *p, size_t stride, size_t i) {
		P521Field r;
		for (int j = 0; j < N; j++)
			r.v[j] = p[j * stride + i];
		return r;
	}
	SPV1_HD static void store(const P521Field &a, Limb *p, size_t stride, size_t i) {
		for (int j = 0; j < N; j++)
			p[j * stride + i] = a.v[j];
	}
};

} // namespace spv1
