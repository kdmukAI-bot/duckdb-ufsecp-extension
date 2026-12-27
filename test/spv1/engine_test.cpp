// Checks the engine against the draft BIP's test vectors (see vectors.py), then times it.
//
//   engine_test <cases> [cpu|cuda] [rows to time, 0 for none] [labels]
//   engine_test <cases> tweaks     prints the cases with tweak points for sql_test.py
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <thread>

#include "engine.hpp"
#include "scan.hpp"

using Bytes = std::vector<uint8_t>;
using namespace spv1;

static Bytes unhex(const std::string &s) {
	Bytes out;
	if (s != "-")
		for (size_t i = 0; i + 1 < s.size(); i += 2)
			out.push_back(uint8_t(strtoul(s.substr(i, 2).c_str(), nullptr, 16)));
	return out;
}

static std::vector<std::string> split(const std::string &s) {
	std::vector<std::string> out;
	std::stringstream in(s == "-" ? "" : s);
	for (std::string item; std::getline(in, item, ',');)
		out.push_back(item);
	return out;
}

struct Rows1 {
	Bytes tx, tp, has;
	std::vector<int64_t> outputs;
	std::vector<uint32_t> offsets, lengths;
	void add(const uint8_t *x, const uint8_t *p, uint8_t h, const std::vector<int64_t> &outs) {
		tx.insert(tx.end(), x, x + XY_X);
		tp.insert(tp.end(), p, p + XY_P);
		has.push_back(h);
		offsets.push_back(uint32_t(outputs.size()));
		lengths.push_back(uint32_t(outs.size()));
		outputs.insert(outputs.end(), outs.begin(), outs.end());
	}
	Chunk chunk() const {
		Chunk c;
		c.n = uint32_t(has.size());
		c.tweak_x = tx.data();
		c.tweak_p = tp.data();
		c.has = has.data();
		c.outputs = outputs.data();
		c.total_outputs = uint32_t(outputs.size());
		c.offsets = offsets.data();
		c.lengths = lengths.data();
		return c;
	}
};

static bool cuda = false;

// "-" if there is no key on the curve, "0" if there is one but no tweak point
static std::string hex(const uint8_t *bytes, int size, int has, int bit) {
	if (!(has & bit))
		return has & (bit << 2) ? "0" : "-";
	std::string out;
	for (int i = 0; i < size; i++) {
		char two[3];
		snprintf(two, sizeof two, "%02x", bytes[i]);
		out += two;
	}
	return out;
}

static std::vector<uint8_t> scan(const Plan &plan, const Rows1 &rows) {
	std::vector<uint8_t> matches(rows.has.size());
#ifdef SPV1_CUDA
	if (cuda) {
		scan_cuda(0, plan, rows.chunk(), matches.data());
		return matches;
	}
#endif
	scan_cpu(plan, rows.chunk(), matches.data());
	return matches;
}

int main(int argc, char **argv) {
	cuda = argc > 2 && !strcmp(argv[2], "cuda");
	bool tweaks = argc > 2 && !strcmp(argv[2], "tweaks");
	std::ifstream in(argv[1]);
	std::string line;
	int cases = 0, paid = 0, bad = 0;
	std::map<std::string, Plan> plans;
	// All of a paycode's cases go into one scan, each among rows with nothing to find
	struct Case {
		uint32_t row;
		std::string payment, want;
	};
	std::map<std::string, Rows1> batches;
	std::map<std::string, std::vector<Case>> wanted;
	while (std::getline(in, line)) {
		std::stringstream f(line);
		std::string number, index, payload, sx, sp, labels, outpoint, ax, ap, roots, want;
		f >> number >> index >> payload >> sx >> sp >> labels >> outpoint >> ax >> ap >> roots >> want;
		if (!plans.count(index)) {
			std::vector<uint32_t> ls;
			for (auto &l : split(labels))
				ls.push_back(uint32_t(strtoul(l.c_str(), nullptr, 10)));
			plans[index] = make_plan(unhex(payload), unhex(sx), unhex(sp), ls);
		}
		std::vector<Bytes> kx, kp;
		for (auto &k : split(ax))
			kx.push_back(unhex(k));
		for (auto &k : split(ap))
			kp.push_back(unhex(k));
		uint8_t x[XY_X] = {}, p[XY_P] = {}, has = 0;
		Bytes op = unhex(outpoint);
		if (!kx.empty())
			has |= tweak_point_x(kx, op.data(), x) ? 1 : 4;
		if (!kp.empty())
			has |= tweak_point_p(kp, op.data(), p) ? 2 : 8;
		if (tweaks) {
			printf("%s %s %s %s %s %s %s %s %s %s\n", number.c_str(), index.c_str(), payload.c_str(), sx.c_str(),
			       sp.c_str(), labels.c_str(), hex(x, XY_X, has, 1).c_str(), hex(p, XY_P, has, 2).c_str(), roots.c_str(),
			       want.c_str());
			continue;
		}
		std::vector<int64_t> outs;
		for (auto &r : split(roots))
			outs.push_back(int64_t(strtoull(r.c_str(), nullptr, 16)));
		Rows1 &rows = batches[index];
		std::vector<int64_t> nothing = {42};
		rows.add(x, p, 0, outs);
		rows.add(x, p, has & 1, nothing);
		wanted[index].push_back({uint32_t(rows.has.size()), number, want});
		rows.add(x, p, has, outs);
		rows.add(x, p, has & 2, nothing);
	}
	if (tweaks)
		return 0;
	for (auto &[index, rows] : batches) {
		auto got = scan(plans[index], rows);
		for (auto &c : wanted[index]) {
			bool ok = !got[c.row - 2] && !got[c.row - 1] && (got[c.row] != 0) == (c.want == "1") && !got[c.row + 1];
			cases++;
			paid += c.want == "1";
			if (!ok && bad++ < 10)
				printf("wrong: payment %s, paycode %s: %d, expected %s\n", c.payment.c_str(), index.c_str(),
				       got[c.row], c.want.c_str());
		}
	}
	printf("%s: %d cases, %d paid, %d wrong\n", cuda ? "cuda" : "cpu", cases, paid, bad);
	uint32_t n = argc > 3 ? uint32_t(atol(argv[3])) : 0;
	if (!n || bad)
		return bad != 0;

	// Rows with random points, on both curves; each is some secret times G
	std::mt19937_64 rng(7);
	Bytes xs, ps;
	const int distinct = 512;
	for (int i = 0; i < distinct; i++) {
		uint8_t s[66] = {}, xy[XY_P];
		for (int j = 2; j < 66; j++)
			s[j] = uint8_t(rng());
		s[34] &= 0x7f;
		public_xy_x(s + 34, xy);
		xs.insert(xs.end(), xy, xy + XY_X);
		public_xy_p(s, xy);
		ps.insert(ps.end(), xy, xy + XY_P);
	}
	std::map<std::string, std::string> names = {{"0", "none"}};
	int threads = cuda ? 1 : int(std::thread::hardware_concurrency());
	for (auto &[index, plan0] : plans) {
		// One paycode for each policy with both scan keys and S alone or no escape hatch
		Plan plan = plan0;
		if (!plan.scan_x || !plan.scan_p || plan.hatch == HYBRID_HATCH)
			continue;
		if ((plan.policy == SECP256K1) != (plan.hatch == NO_HATCH))
			continue;
		static std::map<int, bool> seen;
		if (seen[plan.policy])
			continue;
		seen[plan.policy] = true;
		plan.variants = argc > 4 ? uint8_t(2 + atoi(argv[4])) : 2;
		for (int has : {1, 2, 3}) {
			Rows1 rows;
			for (uint32_t i = 0; i < n; i++)
				rows.add(&xs[(i % distinct) * XY_X], &ps[(i % distinct) * XY_P], uint8_t(has), {int64_t(i)});
			scan(plan, rows); // warm up
			auto start = std::chrono::steady_clock::now();
			if (cuda) {
				scan(plan, rows);
			} else {
				std::vector<std::thread> pool;
				for (int t = 0; t < threads; t++)
					pool.emplace_back([&] { scan(plan, rows); });
				for (auto &t : pool)
					t.join();
			}
			double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
			printf("policy %d, inputs on %s: %.0f transactions/s\n", plan.policy,
			       has == 1 ? "secp256k1" : has == 2 ? "P-521    " : "both     ", double(n) * threads / s);
#ifdef SPV1_CUDA
			if (cuda && getenv("SPV1_TIMINGS"))
				printf("%s\n", cuda_timings().c_str());
#endif
			fflush(stdout);
		}
	}
	return 0;
}
