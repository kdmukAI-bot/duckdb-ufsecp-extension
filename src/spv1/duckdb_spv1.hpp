#pragma once

#include "duckdb.hpp"

namespace duckdb {

// Adds spv1_scan, spv1_progress, and spv1_backend
void RegisterSpv1(ExtensionLoader &loader);

} // namespace duckdb
