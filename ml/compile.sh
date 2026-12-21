#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Compile a standalone .rs experiment against the ML library with rustc.
set -eu
if [ "$#" -ne 3 ]; then
    echo "usage: $0 portable|simd experiment.rs executable" >&2
    exit 2
fi
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
mode=$1
src=$2
exe=$3
case "$mode" in
    portable) set -- ;;
    simd) set -- -Zcrate-attr='feature(portable_simd)' --cfg 'feature="simd"' ;;
    *) echo "choose portable or simd for rustc, or use the Rattle Bazel targets" >&2; exit 2 ;;
esac
mkdir -p "$root/ml/build"
tmp=$(mktemp -d "$root/ml/build/experiment.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
"$root/ml/rustc.sh" "$@" --crate-type=rlib --crate-name ml \
    "$root/rattle/library/ml/src/lib.rs" -o "$tmp/libml.rlib"
"$root/ml/rustc.sh" --extern "ml=$tmp/libml.rlib" "$src" -o "$exe"
