#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Shared compiler options for the Rust compatibility path.
set -eu
exec rustc -Funsafe-code -Ftext-direction-codepoint-in-comment \
    -Ftext-direction-codepoint-in-literal --edition=2024 -O -C overflow-checks=yes "$@"
