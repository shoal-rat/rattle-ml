#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")"
mode=${1:-portable}
./build.sh "$mode"
export RATTLE_ML_WORKER="$PWD/build/worker-$mode"
if [ "$mode" = rattle ] || [ "$mode" = native-unproved ]; then
    ./tests/bounds.sh
fi
if [ "$mode" = native-unproved ]; then
    ./compile.sh "$mode" tests/operations.rs "build/operations-$mode"
    "build/operations-$mode"
    if ./compile.sh "$mode" tests/wrong_shape.rs "build/wrong-$mode" 2>"build/wrong-$mode.log"; then
        echo "invalid dimensions accepted" >&2
        exit 1
    fi
    grep -Fq 'expected `&Matrix<3, _>`, found `&Matrix<4, 2>`' "build/wrong-$mode.log"
elif [ "$mode" != rattle ]; then
    rustc --edition=2024 -O --extern "ml=build/libml_$mode.rlib" tests/operations.rs -o "build/operations-$mode"
    "build/operations-$mode"
    if rustc --edition=2024 --extern "ml=build/libml_$mode.rlib" tests/wrong_shape.rs \
        --emit=metadata -o "build/wrong-$mode.rmeta" 2>"build/wrong-$mode.log"; then
        echo "invalid dimensions accepted" >&2
        exit 1
    fi
    grep -q 'E0308' "build/wrong-$mode.log"
fi
python3 tests/profile.py
if [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ]; then
    ./native/build.sh
    python3 tests/heap_policy.py
fi
python3 -m unittest discover -s tests -v
python3 research.py
