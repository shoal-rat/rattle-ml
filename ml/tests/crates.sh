#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Check the fork's crates, using the dependency contracts. No program verdict.
set -eu
cd "$(dirname "$0")/../.."
./ml/tests/bounds.sh
cd rattle
bazel build --define checked=off \
    //research/ml:ml.crate_proof \
    //library/heap:heap.crate_proof \
    //examples/ml_worker:ml_worker.crate_proof \
    //examples/train_bytes:train_bytes.crate_proof
echo "Crate checks complete. Run ./ml/check.sh rattle from the repository root for program verdicts."
