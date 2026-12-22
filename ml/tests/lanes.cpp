// SPDX-License-Identifier: Apache-2.0
// Exercise the device kernel's indexing and reduction on a CPU. See
// test_device.py for the real instructions, scheduling and stream behavior.
#include <cassert>
#include <vector>
#include <random>

struct Index { unsigned x; };
static Index gridDim, blockIdx, threadIdx, blockDim;

// Each lane reads only higher-numbered lanes at the same shuffle. Run those
// first, saving the value they presented at each step of each grid iteration.
static std::vector<long long> offered[32];
static long long shuffle_down(unsigned mask, long long value, unsigned delta) {
    unsigned lane = threadIdx.x % 32;
    auto call = offered[lane].size();
    assert(mask == 0xffffffffu && delta == (16u >> (call % 5)));
    offered[lane].push_back(value);
    if (lane + delta >= 32) return value;
    return offered[lane + delta].at(call);
}

#define ML_KERNEL static
#define ML_SHUFFLE_DOWN shuffle_down
#include "../cuda/qlinear.cu"

static void check_grid(unsigned batch, unsigned rows, unsigned width,
                       unsigned blocks, std::mt19937 &engine) {
    const unsigned outputs = batch * rows;
    std::vector<unsigned char> x(batch * width + 1);
    std::vector<signed char> w(rows * width + 2);
    for (auto &v : x) v = engine() & 255;
    for (auto &v : w) v = int(engine() & 255) - 128;
    for (unsigned j = 0; j < width; ++j) {
        x[1 + j] = 255;
        w[2 + j] = -128;
    }

    constexpr long long sentinel = 1LL << 55;
    std::vector<long long> y(outputs + 2, sentinel);
    blockDim.x = 128;
    gridDim.x = blocks;
    for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x) {
        for (unsigned warp = 0; warp < blockDim.x / 32; ++warp) {
            for (auto &lane : offered) lane.clear();
            for (int lane = 31; lane >= 0; --lane) {
                threadIdx.x = warp * 32 + lane;
                ml_qlinear(x.data()+1, w.data()+2, y.data()+1, outputs, rows, width);
            }
            const unsigned first = blockIdx.x * 4 + warp;
            const unsigned visits = first >= outputs ? 0 : 1 + (outputs - 1 - first) / (blocks * 4);
            for (const auto &lane : offered) assert(lane.size() == visits * 5);
        }
    }
    assert(y.front() == sentinel && y.back() == sentinel);
    for (unsigned i = 0; i < outputs; ++i) {
        long long expected = 0;
        for (unsigned j = 0; j < width; ++j)
            expected += int(x[1 + i / rows * width + j]) * int(w[2 + i % rows * width + j]);
        assert(y[i+1] == expected);
    }
}

int main() {
    std::mt19937 engine(733);
    check_grid(1, 1, 1, 1, engine);
    check_grid(3, 5, 128, 4, engine);
    check_grid(5, 7, 129, 2, engine);
    check_grid(3, 5, 100003, 1, engine);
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
