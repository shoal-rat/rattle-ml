// SPDX-License-Identifier: Apache-2.0
// One warp per output. Accumulate every group of four into a signed 64-bit total.
// The CPU grid test substitutes the two hardware intrinsics and launch indices.
#ifdef __CUDACC__
#define DEVICE __device__ __forceinline__
#else
#define DEVICE inline
#endif

DEVICE unsigned pack4(const unsigned char *p) {
    return unsigned(p[0]) | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16) | (unsigned(p[3]) << 24);
}

DEVICE int dot4(unsigned x, unsigned w) {
#ifdef __CUDACC__
    int result;
    asm("dp4a.u32.s32 %0, %1, %2, 0;" : "=r"(result) : "r"(x), "r"(w));
    return result;
#else
    int sum = 0;
    for (int j = 0; j < 4; ++j) {
        const int weight = (w >> (8 * j)) & 255;
        sum += int((x >> (8 * j)) & 255) * (weight < 128 ? weight : weight - 256);
    }
    return sum;
#endif
}

using U64 = unsigned long long;

DEVICE long long lane_sum(const unsigned char *x, const signed char *w, U64 width, unsigned lane) {
    long long value = 0;
    const U64 stop = width & ~3ULL;
    for (U64 j = lane * 4; j < stop; j += 128)
        value += dot4(pack4(x + j), pack4(reinterpret_cast<const unsigned char *>(w + j)));
    if (stop + lane < width)
        value += int(x[stop + lane]) * int(w[stop + lane]);
    return value;
}

#ifdef __CUDACC__
#define ML_KERNEL extern "C" __global__
#define ML_SHUFFLE_DOWN __shfl_down_sync
#endif

#ifdef ML_KERNEL
ML_KERNEL void ml_qlinear(const unsigned char *x, const signed char *w,
                          long long *y, U64 outputs, U64 rows, U64 width) {
    const unsigned lane = threadIdx.x & 31;
    const U64 stride = U64(gridDim.x) * (blockDim.x / 32);
    for (U64 i = (U64(blockIdx.x) * blockDim.x + threadIdx.x) / 32; i < outputs; i += stride) {
        long long val = lane_sum(x + (i / rows) * width, w + (i % rows) * width, width, lane);
        for (unsigned step = 16; step > 0; step /= 2) {
            const long long peer = ML_SHUFFLE_DOWN(0xffffffffu, val, step);
            if (lane < step)
                val += peer;
        }
        if (!lane)
            y[i] = val;
    }
}
#endif
