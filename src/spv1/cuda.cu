// The CUDA backend of the SP v1 scan
#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <typeinfo>

#include <cuda_runtime.h>

#include "secp256k1.cuh"

#include "scan.hpp"

namespace spv1 {

namespace {

// secp256k1 through UltrafastSecp256k1's device functions
struct FieldX {
	using Fe = secp256k1::cuda::FieldElement;
	using Limb = uint64_t;
	static constexpr int N = 4;
	static constexpr int BYTES = 32;
	static constexpr bool A_IS_MINUS_3 = false;
	static constexpr bool HAS_ENDOMORPHISM = true;
	static constexpr bool PACKS_PARITY = false;
	uint64_t v[4];

	SPV1_HD static const Fe *in(const FieldX &a) {
		return reinterpret_cast<const Fe *>(&a);
	}
	SPV1_HD static Fe *out(FieldX &a) {
		return reinterpret_cast<Fe *>(&a);
	}
	SPV1_HD static FieldX zero() {
		return {{0, 0, 0, 0}};
	}
	SPV1_HD static FieldX one() {
		return {{1, 0, 0, 0}};
	}
	SPV1_HD static FieldX mul(const FieldX &a, const FieldX &b) {
		FieldX r;
		secp256k1::cuda::field_mul(in(a), in(b), out(r));
		return r;
	}
	SPV1_HD static FieldX sqr(const FieldX &a) {
		FieldX r;
		secp256k1::cuda::field_sqr(in(a), out(r));
		return r;
	}
	SPV1_HD static FieldX add(const FieldX &a, const FieldX &b) {
		FieldX r;
		secp256k1::cuda::field_add(in(a), in(b), out(r));
		return r;
	}
	SPV1_HD static FieldX sub(const FieldX &a, const FieldX &b) {
		FieldX r;
		secp256k1::cuda::field_sub(in(a), in(b), out(r));
		return r;
	}
	template <int K>
	SPV1_HD static FieldX times(const FieldX &a) {
		static_assert(K >= 2 && K <= 4, "2, 3, or 4");
		FieldX two = add(a, a);
		return K == 2 ? two : K == 3 ? add(two, a) : add(two, two);
	}
	SPV1_HD static FieldX times_beta(const FieldX &a) {
		FieldX beta = {{0xc1396c28719501eeULL, 0x9cf0497512f58995ULL, 0x6e64479eac3434e9ULL, 0x7ae96a2b657c0710ULL}};
		return mul(a, beta);
	}
	SPV1_HD static FieldX canonical(const FieldX &a) {
		FieldX r;
		secp256k1::cuda::field_normalize(in(a), r.v);
		return r;
	}
	SPV1_HD static bool is_zero(const FieldX &a) {
		FieldX c = canonical(a);
		return !(c.v[0] | c.v[1] | c.v[2] | c.v[3]);
	}
	SPV1_HD static bool is_odd(const FieldX &a) {
		return a.v[0] & 1;
	}
	SPV1_HD static FieldX inv(const FieldX &a) {
		FieldX r;
		secp256k1::cuda::field_inv(in(a), out(r));
		return r;
	}
	SPV1_HD static void to_be(const FieldX &a, uint8_t *o) {
		for (int i = 0; i < 32; i++)
			o[31 - i] = uint8_t(a.v[i / 8] >> (8 * (i % 8)));
	}
	SPV1_HD static FieldX from_le(const uint8_t *p) {
		FieldX r = zero();
		for (int i = 0; i < 32; i++)
			r.v[i / 8] |= uint64_t(p[i]) << (8 * (i % 8));
		return r;
	}
	SPV1_HD static FieldX load(const uint64_t *p, size_t stride, size_t i) {
		return {{p[i], p[stride + i], p[2 * stride + i], p[3 * stride + i]}};
	}
	SPV1_HD static void store(const FieldX &a, uint64_t *p, size_t stride, size_t i) {
		for (int j = 0; j < 4; j++)
			p[j * stride + i] = a.v[j];
	}
};
static_assert(sizeof(FieldX) == sizeof(secp256k1::cuda::FieldElement), "FieldX stands in for a FieldElement");

using FieldP = P521Field<LimbsGpu>;

void check(cudaError_t error, const char *what) {
	if (error != cudaSuccess)
		throw std::runtime_error(std::string("CUDA: ") + what + ": " + cudaGetErrorString(error));
}

// On sm_89, 128-thread blocks and no launch bound are fastest: P-521 can use 255
// registers with little stack instead of spilling to fit more resident threads. Older
// builds keep the sm_61 tuning. Define the macros to benchmark other settings.
#ifndef SPV1_CUDA_BLOCK
#define SPV1_CUDA_BLOCK (SPV1_CUDA_MIN_ARCH >= 80 ? 128 : 256)
#endif
#ifndef SPV1_CUDA_MIN_BLOCKS
#define SPV1_CUDA_MIN_BLOCKS 2
#endif
#ifndef SPV1_CUDA_LAUNCH_BOUNDS
#if SPV1_CUDA_MIN_ARCH >= 80
#define SPV1_CUDA_LAUNCH_BOUNDS
#else
#define SPV1_CUDA_LAUNCH_BOUNDS __launch_bounds__(SPV1_CUDA_BLOCK, SPV1_CUDA_MIN_BLOCKS)
#endif
#endif

template <class Body>
__global__ void SPV1_CUDA_LAUNCH_BOUNDS body_kernel(Body body, uint32_t n) {
	uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
		body(i);
}

#ifndef SPV1_BASE_BITS_P
#define SPV1_BASE_BITS_P (SPV1_CUDA_MIN_ARCH >= 80 ? 14 : 12)
#endif
#ifndef SPV1_BASE_BITS_X
#define SPV1_BASE_BITS_X 12
#endif
// P-521: 37 windows and 87 MB at 14 bits, or 43 windows and 25 MB at 12.
// secp256k1: 22 windows and 6 MB.
constexpr int BASE_BITS_P = SPV1_BASE_BITS_P;
constexpr int BASE_BITS_X = SPV1_BASE_BITS_X;
constexpr uint32_t MAX_ROWS = 1 << 18;

// One device: its tables, and memory that grows to the largest chunk seen. The mutex is held
// for a whole chunk, so scans take turns.
struct Device {
	using X = FieldX;
	using P = FieldP;
	static constexpr uint32_t INVERT_TOGETHER = 32;

	std::mutex mutex;
	int id = 0;
	bool ready = false;
	uint8_t *arena = nullptr;
	size_t used = 0, size = 0;
	std::vector<uint32_t> lists;
	FixedBase<X> table_x {};
	FixedBase<P> table_p {};
	Plan *plan = nullptr;
	bool timed = false;
	std::map<std::string, double> times;

	void prepare() {
		check(cudaSetDevice(id), "selecting the device");
		if (ready)
			return;
		timed = getenv("SPV1_TIMINGS") != nullptr;
		int windows = 0;
		auto px = gpu_table_x(BASE_BITS_X, windows);
		table_x = {to_device(px.data(), px.size()), BASE_BITS_X, windows};
		auto pp = gpu_table_p(BASE_BITS_P, windows);
		table_p = {to_device(pp.data(), pp.size()), BASE_BITS_P, windows};
		check(cudaMalloc(&plan, sizeof(Plan)), "allocating the plan");
		ready = true;
	}
	template <class T>
	T *to_device(const T *p, size_t n) {
		T *d = nullptr;
		check(cudaMalloc(&d, n * sizeof(T)), "allocating a table");
		check(cudaMemcpy(d, p, n * sizeof(T), cudaMemcpyHostToDevice), "copying a table");
		return d;
	}
	void reserve(size_t bytes) {
		used = 0;
		if (bytes <= size)
			return;
		if (arena)
			cudaFree(arena);
		arena = nullptr;
		size = 0;
		check(cudaMalloc(&arena, bytes), "allocating memory for a chunk");
		size = bytes;
	}

	template <class T>
	T *alloc(size_t n) {
		size_t at = (used + 255) & ~size_t(255);
		used = at + n * sizeof(T);
		if (used > size)
			throw std::runtime_error("SP v1 scan: the CUDA arena is too small");
		return reinterpret_cast<T *>(arena + at);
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
	const T *upload(const T *p, size_t n) {
		T *d = alloc<T>(n);
		if (n)
			check(cudaMemcpy(d, p, n * sizeof(T), cudaMemcpyHostToDevice), "copying to the device");
		return d;
	}
	uint8_t *zeroed(size_t n) {
		uint8_t *d = alloc<uint8_t>(n);
		check(cudaMemset(d, 0, n), "clearing device memory");
		return d;
	}
	void download(const uint8_t *from, uint8_t *to, size_t n) {
		check(cudaMemcpy(to, from, n, cudaMemcpyDeviceToHost), "a kernel, or copying its results");
	}
	template <class Body>
	void run(const Body &body, uint32_t n) {
		constexpr uint32_t block = SPV1_CUDA_BLOCK;
		auto start = std::chrono::steady_clock::now();
		body_kernel<Body><<<(n + block - 1) / block, block>>>(body, n);
		check(cudaGetLastError(), "starting a kernel");
		if (timed) {
			check(cudaDeviceSynchronize(), "a kernel");
			times[typeid(Body).name()] +=
			    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
		}
	}
	FixedBase<X> base_x() const {
		return table_x;
	}
	FixedBase<P> base_p() const {
		return table_p;
	}
};

constexpr int MAX_DEVICES = 16;
Device devices[MAX_DEVICES];

} // namespace

int cuda_devices() {
	int n = 0;
	if (cudaGetDeviceCount(&n) != cudaSuccess)
		return 0;
	// A kernel exists only for the architectures this file was compiled for
	int usable = 0;
	for (int i = 0; i < std::min(n, MAX_DEVICES); i++) {
		cudaDeviceProp prop;
		if (cudaGetDeviceProperties(&prop, i) != cudaSuccess || prop.major * 10 + prop.minor < SPV1_CUDA_MIN_ARCH)
			break;
		usable++;
	}
	return usable;
}

void scan_cuda(int device, const Plan &plan, const Chunk &chunk, uint8_t *matches) {
	if (device < 0 || device >= MAX_DEVICES)
		throw std::runtime_error("no such CUDA device");
	Device &d = devices[device];
	std::lock_guard<std::mutex> lock(d.mutex);
	d.id = device;
	d.prepare();
	d.times.clear();
	check(cudaMemcpy(d.plan, &plan, sizeof(Plan), cudaMemcpyHostToDevice), "copying the plan");
	uint32_t most_outputs = 0;
	for (uint32_t from = 0; from < chunk.n; from += MAX_ROWS) {
		uint32_t n = std::min(MAX_ROWS, chunk.n - from);
		most_outputs = std::max(most_outputs, chunk.offsets[from + n - 1] + chunk.lengths[from + n - 1] - chunk.offsets[from]);
	}
	d.reserve(std::min(MAX_ROWS, chunk.n) * bytes_per_row<Device>(plan.kinds) + size_t(most_outputs) * 8 + (64 << 10));
	std::vector<uint32_t> offsets;
	for (uint32_t from = 0; from < chunk.n; from += MAX_ROWS) {
		Chunk part = chunk;
		part.n = std::min(MAX_ROWS, chunk.n - from);
		uint32_t first = chunk.offsets[from];
		offsets.assign(chunk.offsets + from, chunk.offsets + from + part.n);
		for (auto &o : offsets)
			o -= first;
		part.offsets = offsets.data();
		part.lengths = chunk.lengths + from;
		part.outputs = chunk.outputs + first;
		part.total_outputs = offsets.back() + part.lengths[part.n - 1];
		part.tweak_x = chunk.tweak_x ? chunk.tweak_x + size_t(from) * XY_X : nullptr;
		part.tweak_p = chunk.tweak_p ? chunk.tweak_p + size_t(from) * XY_P : nullptr;
		part.has = chunk.has + from;
		d.used = 0;
		Scanner<Device> {d, plan, d.plan}.run(part, matches + from);
	}
}

std::string cuda_timings() {
	std::string out;
	for (auto &[name, ms] : devices[0].times)
		out += "    " + name + " " + std::to_string(ms) + " ms\n";
	return out;
}

} // namespace spv1
