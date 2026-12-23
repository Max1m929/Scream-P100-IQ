#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${LLAMA_DIR:?Set LLAMA_DIR to the pinned llama.cpp checkout}"
L=$(realpath "$LLAMA_DIR")
test "$(git -C "$L" rev-parse HEAD)" = b8cf501a3b19f7c474770e1af8dc87d58af4f9de || { echo "Wrong llama.cpp revision"; exit 1; }
CXX=${CXX:-g++-13}
NVCC=${NVCC:-nvcc}
export CUDA_VISIBLE_DEVICES=''
if [[ ${BUILD_LLAMA:-1} == 1 ]]; then
  cmake -S "$L" -B "$L/build" -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build "$L/build" --target llama mtmd -j "${JOBS:-2}"
fi
mkdir -p build
lib="$L/build/bin"
for profile in fast precision long; do
  dir=build/src-$profile
  mkdir -p "$dir"
  cp -R engine-m5n/src/. "$dir/"
  if [[ $profile != fast ]]; then cp precision/* "$dir/"; fi
  if [[ $profile == long ]]; then cp long/* "$dir/"; fi
  opts=()
  if [[ $profile != fast ]]; then opts=(-DIQ_BLOCK_X_SWIZZLE -DIQ_LATTICE_UNPACK -DIQ_Q4_FAST -DIQ_Q5_VERIFY_RPW=2); fi
  "$NVCC" "${opts[@]}" -DIQ_Q5_PACKED -DIQ_SPECIALIZE -DIQ_BLOCK_GEMM -O3 -std=c++17 -arch=sm_60 -ccbin "$CXX" -diag-suppress 177 -lineinfo \
    -o "build/m5n-$profile" "$dir/m5n.cu" "$dir/gguf_min.cpp" "$dir/q4e_serve.cpp" "$dir/iq_dense.cpp" \
    -I"$L/ggml/include" -L"$lib" -Xlinker="-rpath,$lib" -lggml-base -lcublas
done
for src in serve/m5n_tok serve/m5n_vis ref/ref_dump; do
  "$CXX" -O2 -std=c++17 -I"$L/include" -I"$L/ggml/include" -I"$L/tools/mtmd" -o "build/${src##*/}" \
    "engine-m5n/$src.cpp" -L"$lib" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,"$lib"
done
sha256sum build/m5n-* build/m5n_tok build/m5n_vis build/ref_dump
