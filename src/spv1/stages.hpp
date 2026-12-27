// The stages of an SP v1 scan. Each stage is a loop body: the CPU runs it in a loop, and CUDA
// runs one thread for each index. Points move between stages in structure-of-arrays form.
//
// For one transaction with tweak points T_x and T_p (input_hash * A on each curve), a scan
// checks count k = 0:
//
//   f_x = ser(b_scan_x * T_x), f_p = ser(b_scan_p * T_p), or 00 where a curve doesn't apply
//   h   = f_x || f_p || ser32(0)
//   X'  = X + hash(h) * G on each curve that the spending conditions use
//   root = the coin's tree, compared with the first 8 bytes of each P2MR output's program
//
// and the same root again with each label's points added. The caller derives the coins at
// k = 1 and up from the full transaction, as Frigate's clients do for BIP 352.
#pragma once

#include "curve.hpp"
#include "plan.hpp"

namespace spv1 {

template <class F>
struct Arr {
	typename F::Limb *p;
	size_t stride;
	SPV1_HD F get(size_t i) const {
		return F::load(p, stride, i);
	}
	SPV1_HD void set(size_t i, const F &a) const {
		F::store(a, p, stride, i);
	}
};

template <class F>
SPV1_HD Aff<F> load_xy(const uint8_t *xy) {
	return {F::from_le(xy), F::from_le(xy + F::BYTES)};
}

static constexpr int TABLE = 8; // odd multiples 1, 3, ..., 15, for wNAF of width 5

// The odd multiples of each point. Entry 0 is the point itself; entries 1 to 7 are Jacobian,
// with their Z in tz.
template <class F>
struct OddMultiples {
	const uint32_t *rows;
	const uint8_t *points;
	Arr<F> tx, ty, tz;
	uint32_t m;
	SPV1_HD_CALL void operator()(uint32_t i) const {
		Aff<F> p = load_xy<F>(points + size_t(rows[i]) * 2 * F::BYTES);
		tx.set(i, p.x);
		ty.set(i, p.y);
		Jac<F> d = dbl(to_jac(p));
		Jac<F> t = madd(d, p);
		for (int e = 1; e < TABLE; e++) {
			if (e > 1)
				t = add(t, d);
			tx.set(size_t(e) * m + i, t.x);
			ty.set(size_t(e) * m + i, t.y);
			tz.set(size_t(e - 1) * m + i, t.z);
		}
	}
};

// Inverts z in place. Index t covers items t, t + groups, t + 2 * groups, ... with one
// inversion (Montgomery's trick). A zero counts as one, so it can't spoil its neighbors.
template <class F>
struct BatchInvert {
	Arr<F> z, scratch;
	uint32_t n, groups;
	SPV1_HD_CALL void operator()(uint32_t t) const {
		F acc = F::one();
		uint32_t last = t;
		for (uint32_t i = t; i < n; i += groups) {
			F a = z.get(i);
			if (F::is_zero(a)) {
				a = F::one();
				z.set(i, a);
			}
			scratch.set(i, acc);
			acc = F::mul(acc, a);
			last = i;
		}
		acc = F::inv(acc);
		for (uint32_t i = last;; i -= groups) {
			F a = z.get(i);
			z.set(i, F::mul(acc, scratch.get(i)));
			acc = F::mul(acc, a);
			if (i < groups)
				break;
		}
	}
};

// x = X / Z^2, y = Y / Z^3, in place. Item i of zi belongs to item i + offset of x and y.
template <class F>
struct ToAffine {
	Arr<F> x, y, zi;
	uint32_t offset;
	SPV1_HD_CALL void operator()(uint32_t i) const {
		F z = zi.get(i);
		F z2 = F::sqr(z);
		x.set(offset + i, F::mul(x.get(offset + i), z2));
		y.set(offset + i, F::mul(y.get(offset + i), F::mul(z, z2)));
	}
};

template <class F>
SPV1_HD Aff<F> table_entry(const Arr<F> &tx, const Arr<F> &ty, uint32_t m, uint32_t i, int digit, bool negate) {
	int e = (digit < 0 ? -digit : digit) >> 1;
	Aff<F> p = {tx.get(size_t(e) * m + i), ty.get(size_t(e) * m + i)};
	if ((digit < 0) != negate)
		p.y = F::sub(F::zero(), p.y);
	return p;
}

// scan key * point. Every thread reads the same digits, so no branch here splits a warp.
template <class F>
struct Ladder {
	const Plan *plan;
	Arr<F> tx, ty;    // the affine table
	Arr<F> x, y, z;   // the result
	uint32_t m;

	SPV1_HD static void step(Jac<F> &r, bool &started, const Aff<F> &p) {
		r = started ? madd(r, p) : to_jac(p);
		started = true;
	}

	SPV1_HD_CALL void operator()(uint32_t i) const {
		Jac<F> r = {F::zero(), F::one(), F::zero()};
		bool started = false;
		if (F::HAS_ENDOMORPHISM) {
			for (int bit = DIGITS_X - 1; bit >= 0; bit--) {
				if (started)
					r = dbl(r);
				if (int d = plan->digits_x1[bit])
					step(r, started, table_entry(tx, ty, m, i, d, plan->neg_x1));
				if (int d = plan->digits_x2[bit]) {
					Aff<F> p = table_entry(tx, ty, m, i, d, plan->neg_x2);
					p.x = F::times_beta(p.x);
					step(r, started, p);
				}
			}
		} else {
			for (int bit = DIGITS_P - 1; bit >= 0; bit--) {
				if (started)
					r = dbl(r);
				if (int d = plan->digits_p[bit])
					step(r, started, table_entry(tx, ty, m, i, d, false));
			}
		}
		x.set(i, r.x);
		y.set(i, r.y);
		z.set(i, r.z);
	}
};

// The compressed shared point of each row: f_x or f_p
template <class F>
struct SerializeShared {
	const uint32_t *rows;
	Arr<F> x, y, zi;
	uint8_t *out; // F::BYTES + 1 for each row
	SPV1_HD_CALL void operator()(uint32_t i) const {
		F z = zi.get(i);
		F z2 = F::sqr(z);
		F ax = F::canonical(F::mul(x.get(i), z2));
		F ay = F::canonical(F::mul(y.get(i), F::mul(z, z2)));
		uint8_t *o = out + size_t(rows[i]) * (F::BYTES + 1);
		o[0] = F::is_odd(ay) ? 3 : 2;
		F::to_be(ax, o + 1);
	}
};

// Multiples of the generator: entry (w, d) is d * 2^(bits * w) * G, affine
template <class F>
struct FixedBase {
	const typename F::Limb *table;
	int bits, windows;
	SPV1_HD Aff<F> entry(int w, uint32_t d) const {
		const typename F::Limb *p = table + ((size_t(w) << bits) + d) * 2 * F::N;
		Aff<F> r;
		for (int i = 0; i < F::N; i++) {
			r.x.v[i] = p[i];
			r.y.v[i] = p[F::N + i];
		}
		return r;
	}
	// t * G + start, for a big-endian t of the given size
	SPV1_HD_CALL Jac<F> mul_add(const uint8_t *t, int size, const Aff<F> &start) const {
		Jac<F> r = to_jac(start);
		for (int w = 0; w < windows; w++) {
			uint32_t d = 0;
			int from = w * bits;
			for (int byte = from >> 3; byte <= (from + bits - 1) >> 3 && byte < size; byte++) {
				int shift = 8 * byte - from;
				uint32_t b = t[size - 1 - byte];
				d |= shift >= 0 ? b << shift : b >> -shift;
			}
			d &= (1u << bits) - 1;
			if (d)
				r = madd(r, entry(w, d));
		}
		return r;
	}
};

struct Rows {
	const uint8_t *exchanges; // bit 0: secp256k1 applies, bit 1: P-521 applies
	uint8_t *fx, *fp;         // 33 and 67 bytes for each row

	// Feeds h to a hash
	template <class S>
	SPV1_HD void feed(S &hash, uint32_t row) const {
		if (exchanges[row] & 1)
			hash.update(fx + size_t(row) * 33, 33);
		else
			hash.byte(0);
		if (exchanges[row] & 2)
			hash.update(fp + size_t(row) * 67, 67);
		else
			hash.byte(0);
		for (int i = 0; i < 4; i++)
			hash.byte(0);
	}
};

SPV1_HD const Mid256 &tweak_state(const Plan *plan, int kind, const Mid256 *) {
	return plan->tweak_x[kind];
}
SPV1_HD const Mid512 &tweak_state(const Plan *plan, int kind, const Mid512 *) {
	return plan->tweak_p[kind];
}

// spend key + hash(h) * G for row i % n, and kind i / n: the main tweak, then the hybrid
// escape hatch's. A secp256k1 hash at or above the order would be invalid (about once in
// 2^128); the sum here is then a key nobody is paid under, so it matches nothing.
template <class F, class R>
struct Tweak {
	const Plan *plan;
	const uint8_t *spend;
	Rows rows;
	const uint32_t *active;
	FixedBase<F> base;
	Arr<F> x, y, z;
	uint32_t n;
	SPV1_HD_CALL void operator()(uint32_t i) const {
		Sha<R> hash(tweak_state(plan, i / n, (const Midstate<R> *)nullptr));
		rows.feed(hash, active[i % n]);
		uint8_t t[R::DIGEST];
		hash.final(t);
		Jac<F> r = base.mul_add(t, R::DIGEST, load_xy<F>(spend));
		x.set(i, r.x);
		y.set(i, r.y);
		z.set(i, r.z);
	}
};

// A key as a leaf holds it: x-only on secp256k1 (32 bytes); on P-521, x with the parity of y
// in the top bit (66 bytes)
template <class F>
SPV1_HD void leaf_key(const F &x, const F &y, uint8_t *out) {
	F::to_be(F::canonical(x), out);
	if (F::PACKS_PARITY && F::is_odd(F::canonical(y)))
		out[0] |= 0x80;
	// p has 521 bits, so byte 0 holds bit 520 in its lowest bit, and packed66 puts the
	// parity at bit 527, its highest
}

template <class F>
struct UnlabeledKeys {
	Arr<F> x, y;
	uint8_t *keys;
	SPV1_HD_CALL void operator()(uint32_t i) const {
		leaf_key(x.get(i), y.get(i), keys + size_t(i) * F::BYTES);
	}
};

// The labeled key is (x, y) + label. First its denominator, then the sum.
template <class F>
struct LabelDenominator {
	const uint8_t *label;
	Arr<F> x, d;
	SPV1_HD_CALL void operator()(uint32_t i) const {
		d.set(i, F::sub(F::from_le(label), x.get(i)));
	}
};

template <class F>
struct LabeledKeys {
	const uint8_t *label;
	Arr<F> x, y, di;
	uint8_t *keys;
	SPV1_HD_CALL void operator()(uint32_t i) const {
		Aff<F> l = load_xy<F>(label);
		F px = x.get(i), py = y.get(i);
		F slope = F::mul(F::sub(l.y, py), di.get(i));
		F sx = F::sub(F::sub(F::sqr(slope), px), l.x);
		F sy = F::sub(F::mul(slope, F::sub(px, sx)), py);
		leaf_key(sx, sy, keys + size_t(i) * F::BYTES);
	}
};

// Hashes one leaf script: `<key> op` for each key, behind an optional `<salt> OP_DROP`
struct LeafHasher {
	Sha256 hash;
	SPV1_HD LeafHasher(const Plan *plan, uint8_t version, int script_size) : hash(plan->tap_leaf) {
		hash.byte(version);
		hash.byte(uint8_t(script_size)); // every script is shorter than 253 bytes
	}
	SPV1_HD void push(const uint8_t *data, int size, uint8_t op) {
		hash.byte(uint8_t(size));
		hash.update(data, size);
		hash.byte(op);
	}
};

// Builds each row's tree from the keys of one variant and looks for its root among the row's
// outputs (Hashstone's leaves; see "Under Hashstone" in the draft BIP)
struct TreeMatch {
	const Plan *plan;
	Rows rows;
	const uint32_t *active;
	const uint8_t *keys_x, *keys_p; // n main keys, then n of the hybrid escape hatch
	const int64_t *outputs;
	const uint32_t *offsets, *lengths;
	uint8_t *matches; // for each row, 1 + the variant that matched
	uint32_t n;
	uint8_t variant;

	static constexpr uint8_t CHECKSIG = 0xac, VERIFY = 0xad, DROP = 0x75, TAPSCRIPT = 0xc0, C2 = 0xc2;

	SPV1_HD_CALL void branch(const uint8_t *a, const uint8_t *b, uint8_t *out) const {
		int i = 0;
		while (i < 31 && a[i] == b[i])
			i++;
		bool swap = a[i] > b[i];
		Sha256 hash(plan->tap_branch);
		hash.update(swap ? b : a, 32);
		hash.update(swap ? a : b, 32);
		hash.final(out);
	}

	// A leaf of up to three keys in script order: P-521, secp256k1, S
	SPV1_HD_CALL void leaf(uint8_t version, const uint8_t *p, const uint8_t *x, const uint8_t *s, uint8_t *out) const {
		LeafHasher h(plan, version, (p ? 68 : 0) + (x ? 34 : 0) + (s ? 50 : 0));
		if (p)
			h.push(p, 66, x || s ? VERIFY : CHECKSIG);
		if (x)
			h.push(x, 32, s ? VERIFY : CHECKSIG);
		if (s)
			h.push(s, 48, CHECKSIG);
		h.hash.final(out);
	}

	SPV1_HD_CALL void root(uint32_t i, uint8_t *out) const {
		const uint8_t *none = nullptr;
		const uint8_t *x = keys_x + size_t(i) * 32, *p = keys_p + size_t(i) * 66;
		const uint8_t *hx = x + size_t(n) * 32, *hp = p + size_t(n) * 66;
		const uint8_t *s = plan->shrincs;
		uint8_t main[32], hatch[32], other[32];

		if (plan->policy == P521)
			leaf(C2, p, none, none, main);
		else if (plan->policy == HYBRID)
			leaf(C2, p, x, none, main);
		else
			leaf(TAPSCRIPT, none, x, none, main);

		if (plan->hatch == SHRINCS_HATCH) {
			uint8_t salt[32];
			Sha256 hash(plan->salt);
			rows.feed(hash, active[i]);
			hash.final(salt);
			LeafHasher h(plan, C2, 84);
			h.push(salt, 32, DROP);
			h.push(s, 48, CHECKSIG);
			h.hash.final(hatch);
		} else if (plan->hatch == HYBRID_HATCH) {
			if (plan->policy == EITHER) {
				uint8_t with_x[32], with_p[32];
				leaf(C2, none, hx, s, with_x);
				leaf(C2, hp, none, s, with_p);
				branch(with_x, with_p, hatch);
			} else {
				leaf(C2, plan->uses_p ? hp : none, plan->uses_x ? hx : none, s, hatch);
			}
		}

		if (plan->policy == EITHER) {
			uint8_t p_leaf[32];
			leaf(C2, p, none, none, p_leaf);
			if (plan->hatch == NO_HATCH) {
				branch(main, p_leaf, out);
			} else {
				branch(p_leaf, hatch, other);
				branch(main, other, out);
			}
		} else if (plan->hatch == NO_HATCH) {
			Sha256 hash(plan->dummy);
			rows.feed(hash, active[i]);
			hash.final(other);
			branch(main, other, out);
		} else {
			branch(main, hatch, out);
		}
	}

	SPV1_HD_CALL void operator()(uint32_t i) const {
		uint32_t row = active[i];
		if (matches[row])
			return;
		uint8_t r[32];
		root(i, r);
		uint64_t prefix = 0;
		for (int j = 0; j < 8; j++)
			prefix = (prefix << 8) | r[j];
		for (uint32_t j = 0; j < lengths[row]; j++)
			if (uint64_t(outputs[offsets[row] + j]) == prefix)
				matches[row] = uint8_t(1 + variant);
	}
};

} // namespace spv1
