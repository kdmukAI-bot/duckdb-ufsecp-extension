// Runs the stages over a chunk of rows, for either backend. A backend supplies its fields,
// its memory, and run(body, count).
#pragma once

#include "stages.hpp"

namespace spv1 {

// Input rows, in host memory
struct Chunk {
	uint32_t n = 0;
	const uint8_t *tweak_x = nullptr; // 64 bytes for each row, unread where has bit 0 is clear
	const uint8_t *tweak_p = nullptr; // 132 bytes for each row, unread where has bit 1 is clear
	// Bit 0: the row has T_x; bit 1: it has T_p. Bits 2 and 3: the inputs show keys on
	// secp256k1 or P-521, but the curve has no tweak point (the keys add up to zero, or the
	// input hash is invalid). Such a row pays no paycode with a scan key on that curve.
	const uint8_t *has = nullptr;
	const int64_t *outputs = nullptr; // the first 8 bytes of each P2MR program, big-endian
	uint32_t total_outputs = 0;
	const uint32_t *offsets = nullptr, *lengths = nullptr;
};

template <class B>
struct Scanner {
	using X = typename B::X;
	using P = typename B::P;
	B &b;
	const Plan &plan;        // host
	const Plan *shared_plan; // where the backend reads it

	template <class F>
	Arr<F> arr(size_t n) {
		return {b.template alloc<typename F::Limb>(n * F::N), n};
	}

	template <class F>
	void invert(const Arr<F> &z, uint32_t n) {
		size_t mark = b.mark();
		uint32_t groups = (n + B::INVERT_TOGETHER - 1) / B::INVERT_TOGETHER;
		b.run(BatchInvert<F> {z, arr<F>(n), n, groups}, groups);
		b.release(mark);
	}

	// f = ser(scan key * T) for the listed rows
	template <class F>
	void exchange(const uint32_t *rows, uint32_t m, const uint8_t *points, uint8_t *f) {
		if (!m)
			return;
		size_t mark = b.mark();
		Arr<F> tx = arr<F>(size_t(TABLE) * m), ty = arr<F>(size_t(TABLE) * m);
		Arr<F> x = arr<F>(m), y = arr<F>(m), z = arr<F>(m);
		size_t inner = b.mark();
		Arr<F> tz = arr<F>(size_t(TABLE - 1) * m);
		b.run(OddMultiples<F> {rows, points, tx, ty, tz, m}, m);
		invert(tz, (TABLE - 1) * m);
		b.run(ToAffine<F> {tx, ty, tz, m}, (TABLE - 1) * m);
		b.release(inner);
		b.run(Ladder<F> {shared_plan, tx, ty, x, y, z, m}, m);
		invert(z, m);
		b.run(SerializeShared<F> {rows, x, y, z, f}, m);
		b.release(mark);
	}

	template <class F>
	struct Keys {
		Arr<F> x, y;
		uint8_t *leaf = nullptr;
	};

	template <class F, class R>
	Keys<F> tweak(const uint8_t *spend, const Rows &rows, const uint32_t *active, uint32_t n, const FixedBase<F> &base) {
		uint32_t total = n * plan.kinds;
		Keys<F> k {arr<F>(total), arr<F>(total), b.template alloc<uint8_t>(size_t(total) * F::BYTES)};
		size_t mark = b.mark();
		Arr<F> z = arr<F>(total);
		b.run(Tweak<F, R> {shared_plan, spend, rows, active, base, k.x, k.y, z, n}, total);
		invert(z, total);
		b.run(ToAffine<F> {k.x, k.y, z, 0}, total);
		b.release(mark);
		b.run(UnlabeledKeys<F> {k.x, k.y, k.leaf}, total);
		return k;
	}

	template <class F>
	void label(const Keys<F> &k, const uint8_t *point, uint32_t total) {
		size_t mark = b.mark();
		Arr<F> d = arr<F>(total);
		b.run(LabelDenominator<F> {point, k.x, d}, total);
		invert(d, total);
		b.run(LabeledKeys<F> {point, k.x, k.y, d, k.leaf}, total);
		b.release(mark);
	}

	// matches[i] = 0, or 1 + the variant (0 without a label) whose root row i pays
	void run(const Chunk &c, uint8_t *matches) {
		size_t start = b.mark();
		uint32_t *lists = b.staging(size_t(c.n) * 3 + c.n / 4 + 1);
		uint32_t *lx = lists, *lp = lists + c.n, *la = lp + c.n;
		uint8_t *exchanges = (uint8_t *)(la + c.n);
		uint32_t mx = 0, mp = 0, n = 0;
		for (uint32_t i = 0; i < c.n; i++) {
			uint8_t e = (plan.scan_x ? c.has[i] & 1 : 0) | (plan.scan_p ? c.has[i] & 2 : 0);
			exchanges[i] = e;
			matches[i] = 0;
			bool void_curve = (plan.scan_x && (c.has[i] & 4)) || (plan.scan_p && (c.has[i] & 8));
			if (!e || void_curve || !c.lengths[i])
				continue;
			la[n++] = i;
			if (e & 1)
				lx[mx++] = i;
			if (e & 2)
				lp[mp++] = i;
		}
		if (n) {
			const uint32_t *rows_x = b.upload(lx, mx), *rows_p = b.upload(lp, mp), *active = b.upload(la, n);
			Rows rows {b.upload(exchanges, c.n), b.template alloc<uint8_t>(size_t(c.n) * 33),
			           b.template alloc<uint8_t>(size_t(c.n) * 67)};
			const int64_t *outputs = b.upload(c.outputs, c.total_outputs);
			const uint32_t *offsets = b.upload(c.offsets, c.n), *lengths = b.upload(c.lengths, c.n);
			uint8_t *found = b.zeroed(c.n);

			if (mx)
				exchange<X>(rows_x, mx, b.upload(c.tweak_x, size_t(c.n) * XY_X), rows.fx);
			if (mp)
				exchange<P>(rows_p, mp, b.upload(c.tweak_p, size_t(c.n) * XY_P), rows.fp);

			Keys<X> kx {};
			Keys<P> kp {};
			if (plan.uses_x)
				kx = tweak<X, Sha256Rules>(shared_plan->spend_x, rows, active, n, b.base_x());
			if (plan.uses_p)
				kp = tweak<P, Sha512Rules>(shared_plan->spend_p, rows, active, n, b.base_p());
			for (int v = 0; v < plan.variants; v++) {
				if (v && plan.uses_x)
					label(kx, shared_plan->label_x[v], n * plan.kinds);
				if (v && plan.uses_p)
					label(kp, shared_plan->label_p[v], n * plan.kinds);
				b.run(TreeMatch {shared_plan, rows, active, kx.leaf, kp.leaf, outputs, offsets, lengths, found, n,
				                 uint8_t(v)},
				      n);
			}
			b.download(found, matches, c.n);
		}
		b.release(start);
	}
};

// Memory for each row of a chunk, at most, in bytes: the P-521 table and its inversion
// dominate. `kinds` is the plan's.
template <class B>
constexpr size_t bytes_per_row(int kinds) {
	size_t p = sizeof(typename B::P::Limb) * B::P::N, x = sizeof(typename B::X::Limb) * B::X::N;
	size_t exchange = p * (2 * TABLE + 3 + 2 * (TABLE - 1));
	size_t keys = (p + x) * 4 * kinds + 98 * kinds;
	return (exchange > keys ? exchange : keys) + XY_X + XY_P + 33 + 67 + 64;
}

} // namespace spv1
