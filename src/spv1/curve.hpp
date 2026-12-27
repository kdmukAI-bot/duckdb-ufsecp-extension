// Short Weierstrass curves in Jacobian coordinates, over any field with the interface of
// P521Field. The formulas are from the Explicit-Formulas Database (hyperelliptic.org/EFD).
//
// The additions are incomplete: they are wrong for equal points and for the point at
// infinity. The scan never meets those cases, except with a probability of about 2^-256:
// a ladder adds d * P with d < 16 to m * P with m >= 32, and the fixed-base sum adds windows
// from the lowest up. Every other sum involves a hash output.
#pragma once

#include "p521_field.hpp"

namespace spv1 {

template <class F>
struct Aff {
	F x, y;
};

template <class F>
struct Jac {
	F x, y, z;
};

// dbl-2001-b for a = -3 (3M + 5S), dbl-2009-l for a = 0 (2M + 5S)
template <class F>
SPV1_HD_CALL Jac<F> dbl(const Jac<F> &p) {
	Jac<F> r;
	if (F::A_IS_MINUS_3) {
		F delta = F::sqr(p.z), gamma = F::sqr(p.y);
		F beta = F::mul(p.x, gamma);
		F alpha = F::template times<3>(F::mul(F::sub(p.x, delta), F::add(p.x, delta)));
		F beta4 = F::template times<4>(beta);
		r.x = F::sub(F::sqr(alpha), F::template times<2>(beta4));
		r.z = F::sub(F::sub(F::sqr(F::add(p.y, p.z)), gamma), delta);
		F gg4 = F::template times<4>(F::sqr(gamma));
		r.y = F::sub(F::mul(alpha, F::sub(beta4, r.x)), F::template times<2>(gg4));
	} else {
		F a = F::sqr(p.x), b = F::sqr(p.y);
		F c = F::sqr(b);
		F d = F::template times<2>(F::sub(F::sub(F::sqr(F::add(p.x, b)), a), c));
		F e = F::template times<3>(a);
		r.z = F::template times<2>(F::mul(p.y, p.z));
		r.x = F::sub(F::sqr(e), F::template times<2>(d));
		F c4 = F::template times<4>(c);
		r.y = F::sub(F::mul(e, F::sub(d, r.x)), F::template times<2>(c4));
	}
	return r;
}

// madd-2007-bl (7M + 4S)
template <class F>
SPV1_HD_CALL Jac<F> madd(const Jac<F> &p, const Aff<F> &q) {
	F zz = F::sqr(p.z);
	F h = F::sub(F::mul(q.x, zz), p.x);
	F s2 = F::mul(q.y, F::mul(p.z, zz));
	F hh = F::sqr(h);
	F i = F::template times<4>(hh);
	F j = F::mul(h, i);
	F r = F::template times<2>(F::sub(s2, p.y));
	F v = F::mul(p.x, i);
	Jac<F> o;
	o.x = F::sub(F::sub(F::sqr(r), j), F::template times<2>(v));
	o.y = F::sub(F::mul(r, F::sub(v, o.x)), F::template times<2>(F::mul(p.y, j)));
	o.z = F::sub(F::sub(F::sqr(F::add(p.z, h)), zz), hh);
	return o;
}

// add-2007-bl (11M + 5S)
template <class F>
SPV1_HD_CALL Jac<F> add(const Jac<F> &p, const Jac<F> &q) {
	F z1 = F::sqr(p.z), z2 = F::sqr(q.z);
	F u1 = F::mul(p.x, z2);
	F s1 = F::mul(p.y, F::mul(q.z, z2));
	F h = F::sub(F::mul(q.x, z1), u1);
	F i = F::sqr(F::template times<2>(h));
	F j = F::mul(h, i);
	F r = F::template times<2>(F::sub(F::mul(q.y, F::mul(p.z, z1)), s1));
	F v = F::mul(u1, i);
	Jac<F> o;
	o.x = F::sub(F::sub(F::sqr(r), j), F::template times<2>(v));
	o.y = F::sub(F::mul(r, F::sub(v, o.x)), F::template times<2>(F::mul(s1, j)));
	o.z = F::mul(F::sub(F::sub(F::sqr(F::add(p.z, q.z)), z1), z2), h);
	return o;
}

template <class F>
SPV1_HD Jac<F> to_jac(const Aff<F> &p) {
	return {p.x, p.y, F::one()};
}

} // namespace spv1
