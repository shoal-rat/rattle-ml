#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
"${CC:-cc}" -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared native/host.c -o build/libmlhost.so
