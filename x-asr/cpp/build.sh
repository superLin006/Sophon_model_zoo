#!/usr/bin/env bash
set -euo pipefail

CPP_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$CPP_DIR/../.." && pwd)
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || printf '4')}

docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$REPO_ROOT":/workspace \
  -w /workspace \
  sophon-cross-build bash -lc '
    set -euo pipefail
    cmake -S x-asr/cpp -B x-asr/cpp/build-aarch64 \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
      -DSOPHON_SDK=/workspace/0_Toolkits/soc-sdk-sp4 \
      -DKALDI_FBANK_DIR=/workspace/1_third_party/kaldi_native_fbank
    cmake --build x-asr/cpp/build-aarch64 --target x_asr x_asr_cli sdk_example -j'"$JOBS"'
  '
