// SPDX-License-Identifier: Apache-2.0
// Check packing, tail handling and lane partitioning on a CPU. Only dot4
// and the warp reduction are substituted here. See test_device.py for hardware.
#include "../cuda/qlinear.cu"
#include <cassert>
#include <vector>
#include <random>

int main() {
    std::mt19937 engine(733);
    for (unsigned n : {0, 1, 2, 3, 4, 5, 31, 32, 63, 64, 127, 128, 129, 511, 65537, 1000003}) {
        for (int pass = 0; pass <= 2; ++pass) {
            std::vector<unsigned char> a(n+1);
            std::vector<signed char> b(n+2);
            long long expected = 0;
            for (unsigned i = 0; i < n; ++i) {
                a[i+1] = pass ? 255 : engine() & 255;
                b[i+2] = pass ? (pass == 1 ? -128 : 127) : int(engine() & 255) - 128;
                expected += int(a[i+1])*int(b[i+2]);
            }
            long long actual = 0;
            for (unsigned lane = 0; lane < 32; ++lane)
                actual += lane_sum(a.data()+1, b.data()+2, n, lane);
            assert(actual == expected);
        }
    }
}
