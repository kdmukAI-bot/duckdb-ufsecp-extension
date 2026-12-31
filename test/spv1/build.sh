#!/bin/sh
# Builds the engine test without DuckDB: sh test/spv1/build.sh [cuda architecture, such as 61]
# Needs the UltrafastSecp256k1 submodule, cmake, and g++; and nvcc for CUDA.
set -e
cd "$(dirname "$0")/../.."
out=build/.spv1
lib=$out/lib/src/cpu/libfastsecp256k1.a
mkdir -p $out
if [ ! -f $lib ]; then
    cmake -S UltrafastSecp256k1 -B $out/lib -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
        -DSECP256K1_BUILD_TESTS=OFF -DSECP256K1_BUILD_BENCH=OFF -DSECP256K1_BUILD_EXAMPLES=OFF \
        -DSECP256K1_BUILD_CABI=OFF -DSECP256K1_BUILD_CUDA=OFF -DSECP256K1_BUILD_OPENCL=OFF \
        -DSECP256K1_INSTALL=OFF -DSECP256K1_MARCH=x86-64-v2 -DUFSECP_REFRESH_SOURCE_GRAPH=OFF
    cmake --build $out/lib -j"$(nproc)" --target fastsecp256k1
fi
inc="-Isrc/spv1 -IUltrafastSecp256k1/src/cpu/include"
cpu_flags=
avx=
if [ "$(uname -m)" = x86_64 ]; then
    cpu_flags="-DSPV1_CPU_AVX2=1 -DSPV1_CPU_AVX512=1 -DSPV1_CPU_IFMA=1"
    avx="$out/p521_avx2.o $out/p521_avx512.o $out/p521_ifma.o $out/secp_ifma.o"
    g++ -O3 -std=c++20 -Wall -mavx2 $inc -c src/spv1/p521_avx2.cpp -o $out/p521_avx2.o & jobs=$!
    g++ -O3 -std=c++20 -Wall -mavx512f $inc -c src/spv1/p521_avx512.cpp -o $out/p521_avx512.o & jobs="$jobs $!"
    g++ -O3 -std=c++20 -Wall -mavx512f -mavx512ifma $inc -c src/spv1/p521_ifma.cpp -o $out/p521_ifma.o & jobs="$jobs $!"
    g++ -O3 -std=c++20 -Wall -mavx512f -mavx512ifma $inc -c src/spv1/secp_ifma.cpp -o $out/secp_ifma.o & jobs="$jobs $!"
fi
g++ -O3 -std=c++20 -Wall $cpu_flags $inc -c src/spv1/host.cpp -o $out/host.o & jobs="$jobs $!"
if [ -n "$1" ]; then
    nvcc -arch="sm_$1" -std=c++17 -O3 -DSPV1_CUDA -DSPV1_CUDA_MIN_ARCH="$1" -Isrc/spv1 \
        -IUltrafastSecp256k1/src/cuda/include -IUltrafastSecp256k1/include \
        -IUltrafastSecp256k1/src/cpu/include ${SPV1_NVCC_FLAGS:-} -c src/spv1/cuda.cu -o $out/cuda.o & jobs="$jobs $!"
    g++ -O2 -std=c++20 -Wall -DSPV1_CUDA $inc -c test/spv1/engine_test.cpp -o $out/test_cuda.o & jobs="$jobs $!"
fi
g++ -O2 -std=c++20 -Wall $inc -c test/spv1/engine_test.cpp -o $out/test_cpu.o
for job in $jobs; do wait "$job"; done
g++ $out/test_cpu.o $out/host.o $avx $lib -lpthread -o $out/test_cpu
[ -z "$1" ] || g++ $out/test_cuda.o $out/cuda.o $out/host.o $avx $lib -lcudart_static -lpthread -ldl -lrt -o $out/test_cuda
