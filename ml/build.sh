#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
mkdir -p ml/build
mode=${1:-portable}
case "$mode" in
  rattle)
    (cd rattle && bazel build //examples/ml_worker:ml_worker //examples/train_bytes:train_bytes)
    cp rattle/bazel-bin/examples/ml_worker/ml_worker ml/build/worker-rattle
    cp rattle/bazel-bin/examples/train_bytes/train_bytes ml/build/train-rattle
    exit 0 ;;
  native-unproved)
    ml/rattle.sh ml_worker rattle/examples/ml_worker/src/main.rs ml/build/worker-native-unproved
    ml/rattle.sh train_bytes rattle/examples/train_bytes/src/main.rs ml/build/train-native-unproved
    exit 0 ;;
  portable) set -- ;;
  simd) set -- -Zcrate-attr='feature(portable_simd)' --cfg 'feature="simd"' ;;
  *) echo "usage: $0 [portable|simd|native-unproved|rattle]" >&2; exit 2 ;;
esac
ml/rustc.sh "$@" --crate-type=rlib --crate-name ml \
    rattle/research/ml/src/lib.rs -o "ml/build/libml_$mode.rlib"
ml/rustc.sh --extern "ml=ml/build/libml_$mode.rlib" \
    rattle/examples/ml_worker/src/main.rs -o "ml/build/worker-$mode"
ml/rustc.sh --extern "ml=ml/build/libml_$mode.rlib" \
    rattle/examples/train_bytes/src/main.rs -o "ml/build/train-$mode"
