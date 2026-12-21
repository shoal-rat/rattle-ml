#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Recheck dependencies too. Verify that tightening the 65536-byte bound by
# one below the worst case gives a rejected proof, not a successful build.
set -eu
cd "$(dirname "$0")/../.."
checker=${ANTT:-$PWD/rattle/build/cargo/release/antt}
src=ml/proofs/src/Lib.antt
"$checker" check --no-cache -j 3 "$src"
mkdir -p ml/build
tmp=$(mktemp -d "$PWD/ml/build/bounds.XXXXXXXX")
trap 'rm -f "$tmp/src/Lib.antt" "$tmp/antt-project.json" "$tmp/log"; rmdir "$tmp/src" "$tmp"' EXIT
mkdir "$tmp/src"
sed 's|../../antt/|../../../antt/|g' ml/proofs/antt-project.json > "$tmp/antt-project.json"
sed 's/2147483647/2139095039/' "$src" > "$tmp/src/Lib.antt"
status=0
"$checker" check --no-cache -j 3 "$tmp/src/Lib.antt" > "$tmp/log" 2>&1 || status=$?
if [ "$status" -ne 1 ] || ! grep -q 'worker_sum' "$tmp/log" || ! grep -q '1 rejected, 0 with holes' "$tmp/log"; then
    cat "$tmp/log" >&2
    exit 1
fi
echo 'AnTT rejected the false accumulator bound.'
