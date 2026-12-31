#include "engine.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <mutex>

#include "scan.hpp"

#include <secp256k1/field.hpp>
#include <secp256k1/glv.hpp>
#include <secp256k1/scalar.hpp>

namespace spv1 {

#ifdef SPV1_CPU_AVX2
void ladder_p_avx2(const Plan *plan, uint64_t *tx, uint64_t *ty, size_t table_stride, uint64_t *x, uint64_t *y,
                   uint64_t *z, size_t stride, uint32_t n);
#endif
#ifdef SPV1_CPU_AVX512
void ladder_p_avx512(const Plan *plan, uint64_t *tx, uint64_t *ty, size_t table_stride, uint64_t *x, uint64_t *y,
                     uint64_t *z, size_t stride, uint32_t n);
#endif
#ifdef SPV1_CPU_IFMA
void ladder_x_ifma(const Plan *plan, uint64_t *tx, uint64_t *ty, size_t table_stride, uint64_t *x, uint64_t *y,
                   uint64_t *z, size_t stride, uint32_t n);
void ladder_p_ifma(const Plan *plan, uint64_t *tx, uint64_t *ty, size_t table_stride, uint64_t *x, uint64_t *y,
                   uint64_t *z, size_t stride, uint32_t n);
#endif

namespace {

using Bytes = std::vector<uint8_t>;

// ---------------------------------------------------------------------------------------
// The CPU's fields and backend
// ---------------------------------------------------------------------------------------

struct FieldX {
	using Fe = secp256k1::fast::FieldElement;
	using Limb = uint64_t;
	static constexpr int N = 4;
	static constexpr int BYTES = 32;
	static constexpr bool A_IS_MINUS_3 = false;
	static constexpr bool HAS_ENDOMORPHISM = true;
	static constexpr bool PACKS_PARITY = false;
	uint64_t v[4];

	static Fe fe(const FieldX &a) {
		return Fe::from_limbs_raw({a.v[0], a.v[1], a.v[2], a.v[3]});
	}
	static FieldX from(const Fe &a) {
		auto &l = a.limbs();
		return {{l[0], l[1], l[2], l[3]}};
	}
	static FieldX zero() {
		return {{0, 0, 0, 0}};
	}
	static FieldX one() {
		return {{1, 0, 0, 0}};
	}
	static FieldX mul(const FieldX &a, const FieldX &b) {
		return from(fe(a) * fe(b));
	}
	static FieldX sqr(const FieldX &a) {
		return from(fe(a).square());
	}
	static FieldX add(const FieldX &a, const FieldX &b) {
		return from(fe(a) + fe(b));
	}
	static FieldX sub(const FieldX &a, const FieldX &b) {
		return from(fe(a) - fe(b));
	}
	template <int K>
	static FieldX times(const FieldX &a) {
		FieldX two = add(a, a);
		return K == 2 ? two : K == 3 ? add(two, a) : add(two, two);
	}
	static FieldX times_beta(const FieldX &a) {
		static const FieldX beta = {
		    {0xc1396c28719501eeULL, 0x9cf0497512f58995ULL, 0x6e64479eac3434e9ULL, 0x7ae96a2b657c0710ULL}};
		return mul(a, beta);
	}
	static FieldX canonical(const FieldX &a) {
		return a;
	}
	static bool is_zero(const FieldX &a) {
		return !(a.v[0] | a.v[1] | a.v[2] | a.v[3]);
	}
	static bool is_odd(const FieldX &a) {
		return a.v[0] & 1;
	}
	static FieldX inv(const FieldX &a) {
		return from(fe(a).inverse());
	}
	static FieldX sqrt(const FieldX &a) {
		return from(fe(a).sqrt());
	}
	static void to_be(const FieldX &a, uint8_t *out) {
		for (int i = 0; i < 32; i++)
			out[31 - i] = uint8_t(a.v[i / 8] >> (8 * (i % 8)));
	}
	static FieldX from_le(const uint8_t *in) {
		FieldX r = zero();
		for (int i = 0; i < 32; i++)
			r.v[i / 8] |= uint64_t(in[i]) << (8 * (i % 8));
		return r;
	}
	static FieldX load(const uint64_t *p, size_t stride, size_t i) {
		return {{p[i], p[stride + i], p[2 * stride + i], p[3 * stride + i]}};
	}
	static void store(const FieldX &a, uint64_t *p, size_t stride, size_t i) {
		for (int j = 0; j < 4; j++)
			p[j * stride + i] = a.v[j];
	}
};

using FieldP = P521Field<LimbsCpu>;

template <class F>
const uint8_t *generator_le();
template <>
const uint8_t *generator_le<FieldX>() {
	static const uint8_t xy[64] = {
	    0x98, 0x17, 0xf8, 0x16, 0x5b, 0x81, 0xf2, 0x59, 0xd9, 0x28, 0xce, 0x2d, 0xdb, 0xfc, 0x9b, 0x02,
	    0x07, 0x0b, 0x87, 0xce, 0x95, 0x62, 0xa0, 0x55, 0xac, 0xbb, 0xdc, 0xf9, 0x7e, 0x66, 0xbe, 0x79,
	    0xb8, 0xd4, 0x10, 0xfb, 0x8f, 0xd0, 0x47, 0x9c, 0x19, 0x54, 0x85, 0xa6, 0x48, 0xb4, 0x17, 0xfd,
	    0xa8, 0x08, 0x11, 0x0e, 0xfc, 0xfb, 0xa4, 0x5d, 0x65, 0xc4, 0xa3, 0x26, 0x77, 0xda, 0x3a, 0x48};
	return xy;
}

const char *const P521_GX = "00c6858e06b70404e9cd9e3ecb662395b4429c648139053fb521f828af606b4d3dbaa14b5e77"
                            "efe75928fe1dc127a2ffa8de3348b3c1856a429bf97e7e31c2e5bd66";
const char *const P521_GY = "011839296a789a3bc0045c8a5fb42c7d1bd998f54449579b446817afbd17273e662c97ee7299"
                            "5ef42640c550b9013fad0761353c7086a272c24088be94769fd16650";
const char *const P521_B = "0051953eb9618e1c9a1f929a21a0b68540eea2da725b99b315f3b8b489918ef109e156193951"
                           "ec7e937b1652c0bd3bb1bf073573df883d2c34f1ef451fd46b503f00";
const char *const P521_N = "01fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffa51868783"
                           "bf2f966b7fcc0148f709a5d03bb5c9b8899c47aebb6fb71e91386409";
const char *const SECP_N = "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141";

Bytes unhex(const char *s) {
	Bytes out;
	auto nibble = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
	for (; *s; s += 2)
		out.push_back(uint8_t(nibble(s[0]) << 4 | nibble(s[1])));
	return out;
}

template <>
const uint8_t *generator_le<FieldP>() {
	static const Bytes xy = [] {
		Bytes x = unhex(P521_GX), y = unhex(P521_GY);
		std::reverse(x.begin(), x.end());
		std::reverse(y.begin(), y.end());
		x.insert(x.end(), y.begin(), y.end());
		return x;
	}();
	return xy.data();
}

// d * 2^(bits * w) * G for every window and digit, as `Out`'s limbs. Entry 0 stays zero.
template <class F, class Out>
std::vector<typename Out::Limb> fixed_table(int bits, int scalar_bits, int &windows) {
	windows = (scalar_bits + bits - 1) / bits;
	size_t per = size_t(1) << bits;
	std::vector<typename Out::Limb> table(windows * per * 2 * Out::N, 0);
	Aff<F> base = load_xy<F>(generator_le<F>());
	std::vector<Jac<F>> points(per + 1);
	std::vector<F> products(per + 1);
	uint8_t be[F::BYTES], le[F::BYTES];
	for (int w = 0; w < windows; w++) {
		points[1] = to_jac(base);
		points[2] = dbl(points[1]);
		for (size_t d = 3; d <= per; d++)
			points[d] = madd(points[d - 1], base);
		F acc = F::one();
		for (size_t d = 1; d <= per; d++) {
			products[d] = acc;
			acc = F::mul(acc, points[d].z);
		}
		acc = F::inv(acc);
		for (size_t d = per; d >= 1; d--) {
			F z = F::mul(acc, products[d]);
			acc = F::mul(acc, points[d].z);
			F z2 = F::sqr(z);
			Aff<F> a = {F::canonical(F::mul(points[d].x, z2)), F::canonical(F::mul(points[d].y, F::mul(z, z2)))};
			if (d == per) {
				base = a; // the next window's base; not an entry of this one
				continue;
			}
			typename Out::Limb *at = table.data() + (w * per + d) * 2 * Out::N;
			for (int c = 0; c < 2; c++) {
				F::to_be(c ? a.y : a.x, be);
				std::reverse_copy(be, be + F::BYTES, le);
				Out o = Out::from_le(le);
				std::copy(o.v, o.v + Out::N, at + c * Out::N);
			}
		}
	}
	return table;
}

template <class F, int BITS, int SCALAR_BITS>
FixedBase<F> cpu_base() {
	static int windows;
	static const std::vector<typename F::Limb> table = fixed_table<F, F>(BITS, SCALAR_BITS, windows);
	return {table.data(), BITS, windows};
}

struct CpuBackend {
	using X = FieldX;
	using P = FieldP;
	// One inversion for this many items. Chunks are small, to stay in cache.
	static constexpr uint32_t INVERT_TOGETHER = 256;
	static constexpr uint32_t ROWS = 256;

	std::unique_ptr<uint8_t[]> arena;
	size_t used = 0, size = 0;
	std::vector<uint32_t> lists;

	void reserve(size_t bytes) {
		if (bytes > size) {
			arena.reset(new uint8_t[bytes]);
			size = bytes;
		}
	}
	template <class T>
	T *alloc(size_t n) {
		size_t at = (used + 63) & ~size_t(63);
		used = at + n * sizeof(T);
		if (used > size)
			throw std::runtime_error("SP v1 scan: the CPU arena is too small");
		return reinterpret_cast<T *>(arena.get() + at);
	}
	size_t mark() const {
		return used;
	}
	void release(size_t mark) {
		used = mark;
	}
	uint32_t *staging(size_t words) {
		lists.resize(std::max(lists.size(), words));
		return lists.data();
	}
	template <class T>
	const T *upload(const T *p, size_t) {
		return p; // the host's memory is the backend's
	}
	uint8_t *zeroed(size_t n) {
		uint8_t *p = alloc<uint8_t>(n);
		memset(p, 0, n);
		return p;
	}
	void download(const uint8_t *from, uint8_t *to, size_t n) {
		memcpy(to, from, n);
	}
#ifdef SPV1_CPU_IFMA
	void run(const Ladder<FieldX> &body, uint32_t n) {
		if (__builtin_cpu_supports("avx512ifma")) {
			ladder_x_ifma(body.plan, body.tx.p, body.ty.p, body.tx.stride, body.x.p, body.y.p, body.z.p,
			              body.x.stride, n);
			return;
		}
		for (uint32_t i = 0; i < n; i++)
			body(i);
	}
#endif
#ifdef SPV1_CPU_AVX2
	void run(const Ladder<FieldP> &body, uint32_t n) {
#ifdef SPV1_CPU_IFMA
		if (__builtin_cpu_supports("avx512ifma")) {
			ladder_p_ifma(body.plan, body.tx.p, body.ty.p, body.tx.stride, body.x.p, body.y.p, body.z.p,
			              body.x.stride, n);
			return;
		}
#endif
#ifdef SPV1_CPU_AVX512
		if (__builtin_cpu_supports("avx512f")) {
			ladder_p_avx512(body.plan, body.tx.p, body.ty.p, body.tx.stride, body.x.p, body.y.p, body.z.p,
			                body.x.stride, n);
			return;
		}
#endif
		if (__builtin_cpu_supports("avx2")) {
			ladder_p_avx2(body.plan, body.tx.p, body.ty.p, body.tx.stride, body.x.p, body.y.p, body.z.p,
			              body.x.stride, n);
			return;
		}
		for (uint32_t i = 0; i < n; i++)
			body(i);
	}
#endif
	template <class Body>
	void run(const Body &body, uint32_t n) {
		for (uint32_t i = 0; i < n; i++)
			body(i);
	}
	FixedBase<X> base_x() {
		return cpu_base<X, 8, 256>();
	}
	FixedBase<P> base_p() {
		return cpu_base<P, 8, 512>();
	}
};

// ---------------------------------------------------------------------------------------
// Keys and hashes on the host
// ---------------------------------------------------------------------------------------

template <class R>
struct RawSha : Sha<R> {
	explicit RawSha(const Midstate<R> &initial) : Sha<R>(initial) {
		this->total = 0;
	}
};

const Mid256 INITIAL_256 = {{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                             0x5be0cd19}};
const Mid512 INITIAL_512 = {{0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL,
                             0xa54ff53a5f1d36f1ULL, 0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
                             0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL}};

template <class R>
Midstate<R> tag_state(const Midstate<R> &initial, const char *tag) {
	uint8_t digest[R::DIGEST];
	RawSha<R> name(initial);
	name.update(reinterpret_cast<const uint8_t *>(tag), int(strlen(tag)));
	name.final(digest);
	RawSha<R> prefix(initial);
	prefix.update(digest, R::DIGEST);
	prefix.update(digest, R::DIGEST);
	Midstate<R> m;
	std::copy(prefix.h, prefix.h + 8, m.h);
	return m;
}

Mid256 tag256(const char *tag) {
	return tag_state(INITIAL_256, tag);
}
Mid512 tag512(const char *tag) {
	return tag_state(INITIAL_512, tag);
}

template <class F>
void store_xy(const Aff<F> &a, uint8_t *le) {
	uint8_t be[F::BYTES];
	F::to_be(F::canonical(a.x), be);
	std::reverse_copy(be, be + F::BYTES, le);
	F::to_be(F::canonical(a.y), be);
	std::reverse_copy(be, be + F::BYTES, le + F::BYTES);
}

template <class F>
Aff<F> affine(const Jac<F> &p) {
	F z = F::inv(p.z);
	F z2 = F::sqr(z);
	return {F::mul(p.x, z2), F::mul(p.y, F::mul(z, z2))};
}

template <class F>
bool same(const F &a, const F &b) {
	return F::is_zero(F::sub(a, b));
}

// Complete addition, for sums of keys that anyone can choose. False: the point at infinity.
template <class F>
struct Sum {
	bool any = false;
	Aff<F> p;
	void add(const Aff<F> &q) {
		if (!any) {
			p = q;
			any = true;
		} else if (!same(p.x, q.x)) {
			p = affine(madd(to_jac(p), q));
		} else if (same(p.y, q.y)) {
			p = affine(dbl(to_jac(p)));
		} else {
			any = false;
		}
	}
};

template <class F>
F curve_b();
template <>
FieldX curve_b<FieldX>() {
	return {{7, 0, 0, 0}};
}
template <>
FieldP curve_b<FieldP>() {
	Bytes b = unhex(P521_B);
	std::reverse(b.begin(), b.end());
	return FieldP::from_le(b.data());
}

template <class F>
bool in_field(const uint8_t *be) {
	uint8_t le[F::BYTES], again[F::BYTES];
	std::reverse_copy(be, be + F::BYTES, le);
	if (F::BYTES == 66 && be[0] > 1)
		return false;
	F::to_be(F::canonical(F::from_le(le)), again);
	if (F::BYTES == 32) {
		static const Bytes p = unhex("fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f");
		return memcmp(be, p.data(), 32) < 0;
	}
	return memcmp(be, again, F::BYTES) == 0;
}

template <class F>
Aff<F> decompress(const uint8_t *key, const char *what) {
	if ((key[0] != 2 && key[0] != 3) || !in_field<F>(key + 1))
		throw BadRequest(std::string(what) + " isn't a valid compressed key");
	uint8_t le[F::BYTES];
	std::reverse_copy(key + 1, key + 1 + F::BYTES, le);
	F x = F::from_le(le);
	F rhs = F::mul(F::sqr(x), x);
	if (F::A_IS_MINUS_3)
		rhs = F::sub(rhs, F::template times<3>(x));
	rhs = F::add(rhs, curve_b<F>());
	F y = F::canonical(F::sqrt(rhs));
	if (!same(F::sqr(y), rhs))
		throw BadRequest(std::string(what) + " isn't a point on its curve");
	if (F::is_odd(y) != (key[0] == 3))
		y = F::canonical(F::sub(F::zero(), y));
	return {x, y};
}

bool scalar_ok(const uint8_t *be, const char *order_hex) {
	Bytes n = unhex(order_hex);
	bool zero = std::all_of(be, be + n.size(), [](uint8_t b) { return b == 0; });
	return !zero && memcmp(be, n.data(), n.size()) < 0;
}

// wNAF of width 5: digits are 0 or odd, from -15 to 15
void wnaf(Bytes le, int8_t *digits, int count) {
	le.resize(le.size() + 1, 0);
	auto odd = [&] { return le[0] & 1; };
	for (int i = 0; i < count; i++) {
		int d = 0;
		if (odd()) {
			d = le[0] & 31;
			if (d > 16)
				d -= 32;
			int carry = -d;
			for (size_t j = 0; j < le.size() && carry; j++) {
				int v = le[j] + carry;
				le[j] = uint8_t(v & 255);
				carry = v >> 8;
			}
		}
		digits[i] = int8_t(d);
		for (size_t j = 0; j < le.size(); j++)
			le[j] = uint8_t(le[j] >> 1 | (j + 1 < le.size() ? le[j + 1] << 7 : 0));
	}
	if (std::any_of(le.begin(), le.end(), [](uint8_t b) { return b; }))
		throw std::logic_error("a scalar is too long for its digits");
}

Bytes reversed(const uint8_t *p, size_t n) {
	Bytes out(p, p + n);
	std::reverse(out.begin(), out.end());
	return out;
}

void split_x(const uint8_t *scan_be, Plan &plan) {
	auto split = secp256k1::fast::glv_decompose(secp256k1::fast::Scalar::from_bytes(scan_be));
	auto k1 = split.k1.to_bytes(), k2 = split.k2.to_bytes();
	wnaf(reversed(k1.data(), 32), plan.digits_x1, DIGITS_X);
	wnaf(reversed(k2.data(), 32), plan.digits_x2, DIGITS_X);
	plan.neg_x1 = split.k1_neg;
	plan.neg_x2 = split.k2_neg;
}

// scalar * point through the scan's own ladder
template <class F>
Aff<F> multiply(const Plan &plan, const Aff<F> &p) {
	uint8_t xy[2 * F::BYTES];
	store_xy(p, xy);
	uint32_t row = 0;
	typename F::Limb mem[TABLE * F::N * 2 + (TABLE - 1) * F::N * 2 + 3 * F::N];
	Arr<F> tx {mem, TABLE}, ty {tx.p + TABLE * F::N, TABLE}, tz {ty.p + TABLE * F::N, TABLE - 1},
	    s {tz.p + (TABLE - 1) * F::N, TABLE - 1};
	Arr<F> x {s.p + (TABLE - 1) * F::N, 1}, y {x.p + F::N, 1}, z {y.p + F::N, 1};
	OddMultiples<F> {&row, xy, tx, ty, tz, 1}(0);
	BatchInvert<F> {tz, s, TABLE - 1, 1}(0);
	for (uint32_t i = 0; i < TABLE - 1; i++)
		ToAffine<F> {tx, ty, tz, 1}(i);
	Ladder<F> {&plan, tx, ty, x, y, z, 1}(0);
	return affine(Jac<F> {x.get(0), y.get(0), z.get(0)});
}

template <class F>
Aff<F> generator() {
	return load_xy<F>(generator_le<F>());
}

// secret * G, for a valid big-endian secret
template <class F>
Aff<F> mul_g(const uint8_t *secret_be);
template <>
Aff<FieldX> mul_g<FieldX>(const uint8_t *secret_be) {
	Plan one {};
	split_x(secret_be, one);
	return multiply(one, generator<FieldX>());
}
template <>
Aff<FieldP> mul_g<FieldP>(const uint8_t *secret_be) {
	Plan one {};
	wnaf(reversed(secret_be, 66), one.digits_p, DIGITS_P);
	return multiply(one, generator<FieldP>());
}

template <class R>
void tagged(const Midstate<R> &state, std::initializer_list<const Bytes *> parts, uint8_t *out) {
	Sha<R> hash(state);
	for (auto *part : parts)
		hash.update(part->data(), int(part->size()));
	hash.final(out);
}

template <class F>
bool sum_keys(const std::vector<Bytes> &keys, Aff<F> &sum) {
	Sum<F> total;
	for (auto &key : keys) {
		if (key.size() != F::BYTES + 1)
			throw BadRequest("a counted key has the wrong size");
		total.add(decompress<F>(key.data(), "a counted key"));
	}
	sum = total.p;
	return total.any;
}

template <class F>
Bytes compressed(const Aff<F> &a) {
	Bytes out(F::BYTES + 1);
	out[0] = F::is_odd(F::canonical(a.y)) ? 3 : 2;
	F::to_be(F::canonical(a.x), out.data() + 1);
	return out;
}

template <class F>
void check_scan_key(const uint8_t *secret, const uint8_t *key, const char *curve) {
	Bytes ours = compressed(mul_g<F>(secret));
	if (memcmp(ours.data(), key, F::BYTES + 1) != 0)
		throw BadRequest(std::string("the ") + curve + " scan private key isn't the paycode's");
}

} // namespace

Plan make_plan(const Bytes &payload, const Bytes &scan_x, const Bytes &scan_p, const std::vector<uint32_t> &labels) {
	Plan plan {};

	// Split the paycode before reading the policy byte (draft, "Paycode encoding")
	size_t at = 0;
	auto place = [&](size_t size) -> const uint8_t * {
		if (at >= payload.size())
			throw BadRequest("the paycode ends early");
		const uint8_t *p = payload.data() + at;
		if (*p == 0) {
			at++;
			return nullptr;
		}
		if (payload.size() - at < size)
			throw BadRequest("the paycode ends early");
		at += size;
		return p;
	};
	const uint8_t *scan_key_x = place(33), *spend_v0 = place(33);
	if (at >= payload.size())
		throw BadRequest("the paycode ends early");
	uint8_t byte = payload[at++];
	const uint8_t *spend_v1 = place(33), *scan_key_p = place(67), *spend_key_p = place(67), *s = place(48);

	// Every key present must be valid, whether or not the scan uses it
	Aff<FieldX> spend_x {};
	Aff<FieldP> spend_p {};
	if (scan_key_x)
		decompress<FieldX>(scan_key_x, "place 1");
	if (spend_v0)
		spend_x = decompress<FieldX>(spend_v0, "place 2");
	if (spend_v1)
		spend_x = decompress<FieldX>(spend_v1, "place 4");
	if (scan_key_p)
		decompress<FieldP>(scan_key_p, "place 5");
	if (spend_key_p)
		spend_p = decompress<FieldP>(spend_key_p, "place 6");

	if (byte & 0xf8)
		throw BadRequest("the paycode needs newer software: its policy byte has an upgrade bit set");
	plan.policy = byte & 3;
	plan.uses_x = plan.policy != P521;
	plan.uses_p = plan.policy != SECP256K1;
	plan.hatch = !s ? NO_HATCH : byte & 4 ? HYBRID_HATCH : SHRINCS_HATCH;
	plan.kinds = plan.hatch == HYBRID_HATCH ? 2 : 1;
	if (!scan_key_x && !scan_key_p)
		throw BadRequest("the paycode has no scan key");
	if (spend_v0 && !scan_key_x)
		throw BadRequest("place 2 holds a key and place 1 doesn't");
	if (spend_v0 && spend_v1)
		throw BadRequest("places 2 and 4 both hold a key");
	if (plan.uses_x ? !(spend_v0 || spend_v1) : spend_v1 != nullptr)
		throw BadRequest("the secp256k1 spend key doesn't fit the policy");
	if (plan.uses_p != (spend_key_p != nullptr))
		throw BadRequest("the P-521 spend key doesn't fit the policy");
	if ((byte & 4) && !s)
		throw BadRequest("the hybrid escape hatch needs a SHRINCS key");
	if (at != payload.size())
		throw BadRequest("bytes follow the paycode's last place");

	if (scan_x.size() != (scan_key_x ? 32 : 0) || scan_p.size() != (scan_key_p ? 66 : 0))
		throw BadRequest("give one scan private key for each scan key of the paycode: 32 bytes on secp256k1, 66 on P-521");
	if (scan_key_x) {
		if (!scalar_ok(scan_x.data(), SECP_N))
			throw BadRequest("the secp256k1 scan private key is out of range");
		check_scan_key<FieldX>(scan_x.data(), scan_key_x, "secp256k1");
		plan.scan_x = 1;
		split_x(scan_x.data(), plan);
	}
	if (scan_key_p) {
		if (!scalar_ok(scan_p.data(), P521_N))
			throw BadRequest("the P-521 scan private key is out of range");
		check_scan_key<FieldP>(scan_p.data(), scan_key_p, "P-521");
		plan.scan_p = 1;
		wnaf(reversed(scan_p.data(), 66), plan.digits_p, DIGITS_P);
	}

	if (plan.uses_x)
		store_xy(spend_x, plan.spend_x);
	if (plan.uses_p)
		store_xy(spend_p, plan.spend_p);
	if (s)
		memcpy(plan.shrincs, s, 48);

	plan.tweak_x[0] = tag256("SPV1/TweakSecp256k1");
	plan.tweak_x[1] = tag256("SPV1/HatchTweakSecp256k1");
	plan.tweak_p[0] = tag512("SPV1/TweakP521");
	plan.tweak_p[1] = tag512("SPV1/HatchTweakP521");
	plan.salt = tag256("SPV1/Salt");
	plan.dummy = tag256("SPV1/Dummy");
	plan.tap_leaf = tag256("TapLeaf");
	plan.tap_branch = tag256("TapBranch");

	const Bytes &b_label = scan_key_x ? scan_x : scan_p;
	std::vector<uint32_t> all = {0};
	for (uint32_t m : labels)
		if (std::find(all.begin(), all.end(), m) == all.end())
			all.push_back(m);
	if (all.size() + 1 > MAX_VARIANTS)
		throw BadRequest("too many labels");
	plan.variants = 1;
	for (uint32_t m : all) {
		Bytes ser = {uint8_t(m >> 24), uint8_t(m >> 16), uint8_t(m >> 8), uint8_t(m)};
		uint8_t lx[32], lp[66] = {0, 0};
		tagged(tag256("BIP0352/Label"), {&b_label, &ser}, lx);
		tagged(tag512("SPV1/LabelP521"), {&b_label, &ser}, lp + 2);
		// The draft: a receiver doesn't use a label whose tweak is invalid on either curve
		int v = plan.variants++;
		if (!scalar_ok(lx, SECP_N) || !scalar_ok(lp, P521_N))
			throw BadRequest("label " + std::to_string(m) + " has an invalid tweak");
		if (plan.uses_x)
			store_xy(mul_g<FieldX>(lx), plan.label_x[v]);
		if (plan.uses_p)
			store_xy(mul_g<FieldP>(lp), plan.label_p[v]);
	}
	return plan;
}

void scan_cpu(const Plan &plan, const Chunk &chunk, uint8_t *matches) {
	thread_local CpuBackend backend;
	backend.reserve(CpuBackend::ROWS * (bytes_per_row<CpuBackend>(plan.kinds) + 64) + 64 * 64);
	for (uint32_t from = 0; from < chunk.n; from += CpuBackend::ROWS) {
		Chunk part = chunk;
		part.n = std::min(CpuBackend::ROWS, chunk.n - from);
		part.tweak_x = chunk.tweak_x ? chunk.tweak_x + size_t(from) * XY_X : nullptr;
		part.tweak_p = chunk.tweak_p ? chunk.tweak_p + size_t(from) * XY_P : nullptr;
		part.has = chunk.has + from;
		part.offsets = chunk.offsets + from;
		part.lengths = chunk.lengths + from;
		backend.used = 0;
		Scanner<CpuBackend> {backend, plan, &plan}.run(part, matches + from);
	}
}

bool tweak_point_x(const std::vector<Bytes> &keys, const uint8_t outpoint[36], uint8_t *out) {
	Aff<FieldX> sum;
	if (!sum_keys(keys, sum))
		return false;
	Bytes point(outpoint, outpoint + 36), a = compressed(sum);
	uint8_t hash[32];
	tagged(tag256("BIP0352/Inputs"), {&point, &a}, hash);
	if (!scalar_ok(hash, SECP_N))
		return false;
	Plan one {};
	split_x(hash, one);
	store_xy(multiply(one, sum), out);
	return true;
}

bool tweak_point_p(const std::vector<Bytes> &keys, const uint8_t outpoint[36], uint8_t *out) {
	Aff<FieldP> sum;
	if (!sum_keys(keys, sum))
		return false;
	Bytes point(outpoint, outpoint + 36), a = compressed(sum);
	uint8_t hash[66] = {0, 0};
	tagged(tag512("SPV1/InputsP521"), {&point, &a}, hash + 2);
	if (!scalar_ok(hash, P521_N))
		return false;
	Plan one {};
	wnaf(reversed(hash, 66), one.digits_p, DIGITS_P);
	store_xy(multiply(one, sum), out);
	return true;
}

std::vector<uint32_t> gpu_table_p(int bits, int &windows) {
	return fixed_table<FieldP, P521Field<LimbsGpu>>(bits, 512, windows);
}

std::vector<uint64_t> gpu_table_x(int bits, int &windows) {
	return fixed_table<FieldX, FieldX>(bits, 256, windows);
}

void public_xy_x(const uint8_t secret[32], uint8_t *out) {
	store_xy(mul_g<FieldX>(secret), out);
}

void public_xy_p(const uint8_t secret[66], uint8_t *out) {
	store_xy(mul_g<FieldP>(secret), out);
}

} // namespace spv1
