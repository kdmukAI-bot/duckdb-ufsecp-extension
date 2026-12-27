// What one scan needs, computed once on the host and shared by every row and both backends.
// Points are little-endian bytes (x, then y), so the plan doesn't depend on a field's limbs.
#pragma once

#include "hash.hpp"

namespace spv1 {

static constexpr int MAX_VARIANTS = 64; // no label, label 0, and the receiver's own labels
static constexpr int XY_X = 64;         // a secp256k1 point: x and y, 32 bytes each
static constexpr int XY_P = 132;        // a P-521 point: x and y, 66 bytes each
static constexpr int DIGITS_X = 130;    // wNAF digits of half a scalar (GLV)
static constexpr int DIGITS_P = 522;

enum Policy : uint8_t { SECP256K1 = 0, P521 = 1, HYBRID = 2, EITHER = 3 };
enum Hatch : uint8_t { NO_HATCH = 0, SHRINCS_HATCH = 1, HYBRID_HATCH = 2 };

struct Plan {
	uint8_t scan_x, scan_p; // whether the paycode has a scan key on each curve
	uint8_t uses_x, uses_p; // whether the spending conditions use each curve
	uint8_t policy, hatch;
	uint8_t kinds;          // 2 with a hybrid escape hatch, which has tweaks of its own
	uint8_t variants;

	// The scan private keys. secp256k1: k = k1 + k2 * lambda, each half with its sign
	int8_t digits_x1[DIGITS_X], digits_x2[DIGITS_X];
	uint8_t neg_x1, neg_x2;
	int8_t digits_p[DIGITS_P];

	Mid256 tweak_x[2]; // SPV1/TweakSecp256k1, SPV1/HatchTweakSecp256k1
	Mid512 tweak_p[2]; // SPV1/TweakP521, SPV1/HatchTweakP521
	Mid256 salt, dummy, tap_leaf, tap_branch;

	uint8_t spend_x[XY_X], spend_p[XY_P];
	uint8_t shrincs[48];
	// Each variant's point, added to every tweaked key. Variant 0 has no label.
	uint8_t label_x[MAX_VARIANTS][XY_X], label_p[MAX_VARIANTS][XY_P];
};

} // namespace spv1
