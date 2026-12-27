// The host's interface to the SP v1 scan: what a paycode's scan needs, and the two backends.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "plan.hpp"

namespace spv1 {

struct Chunk;

// Why a request can't be scanned
struct BadRequest : std::runtime_error {
	using std::runtime_error::runtime_error;
};

// The scan of one paycode. `payload` is the paycode's data part: the seven places, without
// the version character. The scan private keys are big-endian, 32 and 66 bytes, and empty for
// a curve on which the paycode has no scan key; each must match the paycode's scan key.
// Label 0 is always scanned, as the draft asks of receivers.
Plan make_plan(const std::vector<uint8_t> &payload, const std::vector<uint8_t> &scan_x,
               const std::vector<uint8_t> &scan_p, const std::vector<uint32_t> &labels);

// matches[i] = 0, or 1 + the variant that row i pays: 1 without a label, 2 for label 0, then
// the labels in the order given (repeats of earlier ones left out)
void scan_cpu(const Plan &plan, const Chunk &chunk, uint8_t *matches);

// A tweak point for the index: input_hash * A on each curve, from the sum of the counted
// keys. Returns false if the sum is the point at infinity or the hash is invalid: then the
// transaction pays nothing on this curve. Keys are compressed (33 or 67 bytes); out gets
// little-endian x and y (64 or 132 bytes). Throws BadRequest for a key off its curve.
bool tweak_point_x(const std::vector<std::vector<uint8_t>> &keys, const uint8_t outpoint[36], uint8_t *out);
bool tweak_point_p(const std::vector<std::vector<uint8_t>> &keys, const uint8_t outpoint[36], uint8_t *out);

// Fixed-base tables for the GPU, in its limb layouts: bits per window as given
std::vector<uint32_t> gpu_table_p(int bits, int &windows);
std::vector<uint64_t> gpu_table_x(int bits, int &windows);

// Test vectors and benchmarks: secret * G, little-endian x and y; the secret big-endian
void public_xy_x(const uint8_t secret[32], uint8_t *out);
void public_xy_p(const uint8_t secret[66], uint8_t *out);

#ifdef SPV1_CUDA
int cuda_devices(); // how many devices this build can use
void scan_cuda(int device, const Plan &plan, const Chunk &chunk, uint8_t *matches);
std::string cuda_timings(); // the last chunk's time by stage, when SPV1_TIMINGS is set
#endif

} // namespace spv1
