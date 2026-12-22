#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Quick local experiments with the fork's actual compiler. This path is
# deliberately distinct from the proof-producing Bazel build.
set -eu
if [ "$#" -ne 3 ]; then
    echo "usage: $0 CRATE SOURCE OUTPUT" >&2
    exit 2
fi
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
compiler=${RATTLE:-"$root/rattle/build/rattle"}
if [ ! -x "$compiler" ]; then
    echo "Bootstrap Rattle first. See rattle/README.md." >&2
    exit 1
fi
src=$(realpath "$2")
out=$(realpath -m "$3")
compiler=$(realpath "$compiler")
cd "$root/rattle"
exec "$compiler" build -Oml --unproved --crate-name "$1" --output "$out" \
    --library-crates core,os,access,heap,global,alloc,std --feature ml/simd \
    core=library/core/src/lib.rt os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    ml=research/ml/src/lib.rs,core,std "$1=$src,core,std,ml"
