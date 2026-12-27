// DuckDB functions for scanning SP v1 paycodes (silent payments over P2MR). They follow
// ufsecp_scan: rows in, matching rows out, on the GPU if there is one.
#include "duckdb_spv1.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "engine.hpp"
#include "scan.hpp"

namespace duckdb {

namespace {

struct Progress {
	std::atomic<uint64_t> received {0}, processed {0};
	uint64_t total = 0; // 0: not given
};

std::mutex g_progress_lock;
std::unordered_map<std::string, std::shared_ptr<Progress>> g_progress; // by paycode payload

int GpuCount() {
#ifdef SPV1_CUDA
	static const int count = spv1::cuda_devices();
	return count;
#else
	return 0;
#endif
}

struct ScanBind : public TableFunctionData {
	spv1::Plan plan {};
	std::string payload;
	idx_t batch_size = 262144;
	bool gpu = false;
	std::shared_ptr<Progress> progress;

	~ScanBind() override {
		std::lock_guard<std::mutex> lock(g_progress_lock);
		auto it = g_progress.find(payload);
		if (it != g_progress.end() && it->second == progress)
			g_progress.erase(it);
	}
};

struct ScanGlobal : public GlobalTableFunctionState {
	idx_t MaxThreads() const override {
		return GlobalTableFunctionState::MAX_THREADS;
	}
};

struct Row {
	std::string txid;
	int32_t height;
	bool has_x, has_p;
	std::string tweak_x, tweak_p;
};

struct ScanLocal : public LocalTableFunctionState {
	std::vector<std::string> txids;
	std::vector<int32_t> heights;
	std::vector<uint8_t> tweak_x, tweak_p, has;
	std::vector<int64_t> outputs;
	std::vector<uint32_t> offsets, lengths;
	std::vector<Row> found;
	idx_t emitted = 0;
	bool finished = false;
	int device = 0;
};

std::vector<uint8_t> BlobOrNothing(const Value &v) {
	if (v.IsNull())
		return {};
	auto &s = StringValue::Get(v);
	return std::vector<uint8_t>(s.begin(), s.end());
}

unique_ptr<FunctionData> Bind(ClientContext &, TableFunctionBindInput &input, vector<LogicalType> &types,
                              vector<string> &names) {
	const char *columns = "spv1_scan's table needs the columns txid BLOB, height INTEGER, tweak_x BLOB, tweak_p BLOB, "
	                      "outputs BIGINT[]";
	vector<LogicalType> want = {LogicalType::BLOB, LogicalType::INTEGER, LogicalType::BLOB, LogicalType::BLOB,
	                            LogicalType::LIST(LogicalType::BIGINT)};
	if (input.input_table_types != want)
		throw BinderException(columns);

	auto bind = make_uniq<ScanBind>();
	std::vector<uint32_t> labels;
	if (!input.inputs[4].IsNull()) {
		for (auto &label : ListValue::GetChildren(input.inputs[4])) {
			if (label.IsNull())
				throw BinderException("a label must not be NULL");
			labels.push_back(UIntegerValue::Get(label));
		}
	}
	auto payload = BlobOrNothing(input.inputs[1]);
	bind->payload = std::string(payload.begin(), payload.end());
	try {
		bind->plan = spv1::make_plan(payload, BlobOrNothing(input.inputs[2]), BlobOrNothing(input.inputs[3]), labels);
	} catch (const spv1::BadRequest &e) {
		throw InvalidInputException("%s", e.what());
	}

	std::string backend = "auto";
	uint64_t total = 0;
	for (auto &named : input.named_parameters) {
		if (named.second.IsNull())
			throw BinderException("%s must not be NULL", named.first);
		if (named.first == "batch_size") {
			auto size = IntegerValue::Get(named.second);
			if (size < 1 || size > 10000000)
				throw BinderException("batch_size must be from 1 to 10,000,000");
			bind->batch_size = idx_t(size);
		} else if (named.first == "total_rows") {
			auto rows = BigIntValue::Get(named.second);
			if (rows < 0)
				throw BinderException("total_rows must not be negative");
			total = uint64_t(rows);
		} else if (named.first == "backend") {
			backend = StringValue::Get(named.second);
		}
	}
	if (backend != "auto" && backend != "cpu" && backend != "gpu")
		throw BinderException("backend must be 'cpu', 'gpu', or 'auto'");
	if (backend == "gpu" && GpuCount() == 0)
		throw BinderException("backend='gpu' requested, but spv1_scan has no GPU it can use");
	bind->gpu = backend != "cpu" && GpuCount() > 0;

	bind->progress = std::make_shared<Progress>();
	bind->progress->total = total;
	{
		// A second scan of the same paycode leaves the first one's progress in place
		std::lock_guard<std::mutex> lock(g_progress_lock);
		g_progress.try_emplace(bind->payload, bind->progress);
	}

	types = {LogicalType::BLOB, LogicalType::INTEGER, LogicalType::BLOB, LogicalType::BLOB};
	names = {"txid", "height", "tweak_x", "tweak_p"};
	return std::move(bind);
}

unique_ptr<GlobalTableFunctionState> InitGlobal(ClientContext &, TableFunctionInitInput &) {
	return make_uniq<ScanGlobal>();
}

unique_ptr<LocalTableFunctionState> InitLocal(ExecutionContext &, TableFunctionInitInput &input,
                                              GlobalTableFunctionState *) {
	auto local = make_uniq<ScanLocal>();
	static std::atomic<int> next {0};
	if (input.bind_data->Cast<ScanBind>().gpu)
		local->device = next.fetch_add(1) % GpuCount();
	return std::move(local);
}

// A tweak point: NULL if the inputs show no key on the curve, and empty if they do but the
// curve has no tweak point (see Chunk::has)
void AddPoint(const UnifiedVectorFormat &column, idx_t at, idx_t size, const char *name, std::vector<uint8_t> &out,
              uint8_t &has, int bit) {
	size_t start = out.size();
	out.resize(start + size);
	if (!column.validity.RowIsValid(at))
		return;
	auto value = UnifiedVectorFormat::GetData<string_t>(column)[at];
	if (value.GetSize() == 0) {
		has |= uint8_t(4 << bit);
		return;
	}
	if (value.GetSize() != size)
		throw InvalidInputException("%s must be NULL, empty, or %llu bytes, got %llu", name, size, value.GetSize());
	memcpy(out.data() + start, value.GetData(), size);
	has |= uint8_t(1 << bit);
}

void Accumulate(ScanLocal &local, DataChunk &input) {
	idx_t count = input.size();
	UnifiedVectorFormat column[5];
	for (int c = 0; c < 5; c++)
		input.data[c].ToUnifiedFormat(count, column[c]);
	auto &child = ListVector::GetEntry(input.data[4]);
	UnifiedVectorFormat values;
	child.ToUnifiedFormat(ListVector::GetListSize(input.data[4]), values);
	auto value = UnifiedVectorFormat::GetData<int64_t>(values);

	for (idx_t i = 0; i < count; i++) {
		idx_t at[5];
		for (int c = 0; c < 5; c++)
			at[c] = column[c].sel->get_index(i);
		if (!column[0].validity.RowIsValid(at[0]) || !column[1].validity.RowIsValid(at[1]) ||
		    !column[4].validity.RowIsValid(at[4]))
			continue;
		uint8_t has = 0;
		AddPoint(column[2], at[2], spv1::XY_X, "tweak_x", local.tweak_x, has, 0);
		AddPoint(column[3], at[3], spv1::XY_P, "tweak_p", local.tweak_p, has, 1);
		local.has.push_back(has);
		local.txids.push_back(UnifiedVectorFormat::GetData<string_t>(column[0])[at[0]].GetString());
		local.heights.push_back(UnifiedVectorFormat::GetData<int32_t>(column[1])[at[1]]);
		auto list = UnifiedVectorFormat::GetData<list_entry_t>(column[4])[at[4]];
		local.offsets.push_back(uint32_t(local.outputs.size()));
		for (idx_t j = 0; j < list.length; j++) {
			auto v = values.sel->get_index(list.offset + j);
			if (values.validity.RowIsValid(v))
				local.outputs.push_back(value[v]);
		}
		local.lengths.push_back(uint32_t(local.outputs.size()) - local.offsets.back());
	}
}

void Process(ScanLocal &local, const ScanBind &bind) {
	idx_t n = local.has.size();
	if (n == 0)
		return;
	spv1::Chunk chunk;
	chunk.n = uint32_t(n);
	chunk.tweak_x = local.tweak_x.data();
	chunk.tweak_p = local.tweak_p.data();
	chunk.has = local.has.data();
	chunk.outputs = local.outputs.data();
	chunk.total_outputs = uint32_t(local.outputs.size());
	chunk.offsets = local.offsets.data();
	chunk.lengths = local.lengths.data();
	std::vector<uint8_t> matches(n);
	bool done = false;
#ifdef SPV1_CUDA
	if (bind.gpu) {
		try {
			spv1::scan_cuda(local.device, bind.plan, chunk, matches.data());
			done = true;
		} catch (const std::exception &e) {
			fprintf(stderr, "[SP v1] %s; scanning this batch on the CPU\n", e.what());
		}
	}
#endif
	if (!done)
		spv1::scan_cpu(bind.plan, chunk, matches.data());

	for (idx_t i = 0; i < n; i++) {
		if (!matches[i])
			continue;
		Row row;
		row.txid = std::move(local.txids[i]);
		row.height = local.heights[i];
		row.has_x = local.has[i] & 1;
		row.has_p = local.has[i] & 2;
		row.tweak_x.assign(reinterpret_cast<char *>(&local.tweak_x[i * spv1::XY_X]), row.has_x ? spv1::XY_X : 0);
		row.tweak_p.assign(reinterpret_cast<char *>(&local.tweak_p[i * spv1::XY_P]), row.has_p ? spv1::XY_P : 0);
		local.found.push_back(std::move(row));
	}
	bind.progress->processed += n;
	local.txids.clear();
	local.heights.clear();
	local.tweak_x.clear();
	local.tweak_p.clear();
	local.has.clear();
	local.outputs.clear();
	local.offsets.clear();
	local.lengths.clear();
}

OperatorResultType Scan(ExecutionContext &, TableFunctionInput &data, DataChunk &input, DataChunk &output) {
	auto &bind = data.bind_data->Cast<ScanBind>();
	auto &local = data.local_state->Cast<ScanLocal>();
	bind.progress->received += input.size();
	Accumulate(local, input);
	if (local.has.size() >= bind.batch_size)
		Process(local, bind);
	output.SetCardinality(0);
	return OperatorResultType::NEED_MORE_INPUT;
}

OperatorFinalizeResultType ScanFinal(ExecutionContext &, TableFunctionInput &data, DataChunk &output) {
	auto &local = data.local_state->Cast<ScanLocal>();
	if (!local.finished) {
		Process(local, data.bind_data->Cast<ScanBind>());
		local.finished = true;
	}
	idx_t count = MinValue<idx_t>(local.found.size() - local.emitted, STANDARD_VECTOR_SIZE);
	for (idx_t i = 0; i < count; i++) {
		auto &row = local.found[local.emitted + i];
		output.SetValue(0, i, Value::BLOB(const_data_ptr_cast(row.txid.data()), row.txid.size()));
		output.SetValue(1, i, Value::INTEGER(row.height));
		output.SetValue(2, i, row.has_x ? Value::BLOB(const_data_ptr_cast(row.tweak_x.data()), row.tweak_x.size())
		                                : Value(LogicalType::BLOB));
		output.SetValue(3, i, row.has_p ? Value::BLOB(const_data_ptr_cast(row.tweak_p.data()), row.tweak_p.size())
		                                : Value(LogicalType::BLOB));
	}
	output.SetCardinality(count);
	local.emitted += count;
	return local.emitted < local.found.size() ? OperatorFinalizeResultType::HAVE_MORE_OUTPUT
	                                          : OperatorFinalizeResultType::FINISHED;
}

} // namespace

void RegisterSpv1(ExtensionLoader &loader) {
	TableFunction scan("spv1_scan",
	                   {LogicalType::TABLE, LogicalType::BLOB, LogicalType::BLOB, LogicalType::BLOB,
	                    LogicalType::LIST(LogicalType::UINTEGER)},
	                   nullptr, Bind, InitGlobal, InitLocal);
	scan.in_out_function = Scan;
	scan.in_out_function_final = ScanFinal;
	scan.named_parameters["batch_size"] = LogicalType::INTEGER;
	scan.named_parameters["backend"] = LogicalType::VARCHAR;
	scan.named_parameters["total_rows"] = LogicalType::BIGINT;
	loader.RegisterFunction(scan);

	ScalarFunction progress("spv1_progress", {LogicalType::BLOB}, LogicalType::DOUBLE,
	                        [](DataChunk &args, ExpressionState &, Vector &result) {
		                        UnaryExecutor::Execute<string_t, double>(
		                            args.data[0], result, args.size(), [](string_t payload) {
			                            std::lock_guard<std::mutex> lock(g_progress_lock);
			                            auto it = g_progress.find(payload.GetString());
			                            if (it == g_progress.end())
				                            return -1.0;
			                            double received = double(it->second->received.load());
			                            double done = double(it->second->processed.load());
			                            double total = it->second->total ? double(it->second->total) : received;
			                            double part = it->second->total ? received : done;
			                            return total > 0 ? MinValue(100.0, part / total * 100.0) : 0.0;
		                            });
	                        });
	progress.stability = FunctionStability::VOLATILE;
	loader.RegisterFunction(progress);

	ScalarFunction backend("spv1_backend", {}, LogicalType::VARCHAR, [](DataChunk &, ExpressionState &, Vector &result) {
		int count = GpuCount();
		result.Reference(Value(count ? "cuda (" + std::to_string(count) + (count == 1 ? " device)" : " devices)") : "cpu"));
	});
	loader.RegisterFunction(backend);
}

} // namespace duckdb
