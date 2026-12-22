// SPDX-License-Identifier: Apache-2.0
// Linux x86-64 host extension. No instruction here changes the Rattle theorem.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <linux/mempolicy.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/shm.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

int ml_avx2(void) { return !!__builtin_cpu_supports("avx2"); }
int ml_vnni(void) {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vnni");
}

unsigned ml_mxcsr(void) { return _mm_getcsr(); }
void ml_flush(int enabled) {
    const unsigned mask = (1u << 15) | (1u << 6);
    unsigned old = _mm_getcsr();
    _mm_setcsr(enabled ? old | mask : old & ~mask);
}
void ml_restore(unsigned saved) { _mm_setcsr(saved & 0xffffu); }

static int64_t scalar(const uint8_t *a, const int8_t *b, size_t n) {
    int64_t sum = 0;
    for (size_t i = 0; i < n; ++i) sum += (int64_t)a[i] * b[i];
    return sum;
}

__attribute__((target("avx512f,avx512vnni")))
static int64_t vnni(const uint8_t *a, const int8_t *b, size_t n) {
    int64_t total = 0;
    // At most 4 * 4096 * 255 * 128 per lane before widening.
    while (n >= 64) {
        size_t blocks = n / 64;
        if (blocks > 4096) blocks = 4096;
        __m512i acc = _mm512_setzero_si512();
        for (size_t i = 0; i < blocks; ++i) {
            acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512(a), _mm512_loadu_si512(b));
            a += 64;
            b += 64;
        }
        int32_t sums[16];
        _mm512_storeu_si512(sums, acc);
        for (int j = 0; j < 16; ++j) total += sums[j];
        n -= 64 * blocks;
    }
    return total + scalar(a, b, n);
}

// AVX2 path avoids pairwise saturation by widening each input before madd.
__attribute__((target("avx2")))
static int64_t dot256(const uint8_t *a, const int8_t *b, size_t n) {
    int64_t total = 0;
    while (n >= 16) {
        size_t blocks = n / 16;
        if (blocks > 8192) blocks = 8192;
        __m256i acc = _mm256_setzero_si256();
        for (size_t i = 0; i < blocks; ++i) {
            __m256i x = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)a));
            __m256i y = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)b));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(x, y));
            a += 16;
            b += 16;
        }
        int32_t sums[8];
        _mm256_storeu_si256((__m256i *)sums, acc);
        for (int j = 0; j < 8; ++j) total += sums[j];
        n -= 16 * blocks;
    }
    return total + scalar(a, b, n);
}

// Buffers must contain n bytes each. A negative return is an error.
int ml_dot(const uint8_t *a, const int8_t *b, size_t n, int64_t *out, int use_simd) {
    if (!out || (!a && n) || (!b && n) || n > INT64_MAX / 32640) return -EINVAL;
    if (use_simd == 1 && ml_vnni() && n >= 64) {
        *out = vnni(a, b, n);
        return 1;
    }
    if (use_simd && ml_avx2() && n >= 16) {
        *out = dot256(a, b, n);
        return 2;
    }
    *out = scalar(a, b, n);
    return 0;
}

// All three matrices are contiguous. The host checks dtypes, devices and
// ownership. Pick an implementation once per matrix, including skinny rows.
int ml_qlinear(const uint8_t *x, const int8_t *w, int64_t *out,
               size_t batch, size_t rows, size_t width) {
    if (!batch || !rows) return 0;
    if (!out || !x || !w || !width) return EINVAL;
    if (width > INT64_MAX / 32640 || width > PTRDIFF_MAX / batch ||
        width > PTRDIFF_MAX / rows || rows > PTRDIFF_MAX / sizeof(*out) / batch)
        return EOVERFLOW;
    int64_t (*kernel)(const uint8_t *, const int8_t *, size_t) = scalar;
    if (width >= 64 && ml_vnni()) kernel = vnni;
    else if (width >= 16 && ml_avx2()) kernel = dot256;
    for (size_t i = 0; i < batch; ++i)
        for (size_t j = 0; j < rows; ++j)
            out[i * rows + j] = kernel(x + i * width, w + j * width, width);
    return 0;
}

__attribute__((target("avx2")))
static size_t vector_cast(const int32_t *x, float *out, size_t n) {
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        __m256i lanes = _mm256_loadu_si256((const __m256i *)(x + i));
        _mm256_storeu_ps(out + i, _mm256_cvtepi32_ps(lanes));
    }
    return i;
}

void ml_cast(const int32_t *x, float *out, size_t n) {
    size_t i = ml_avx2() ? vector_cast(x, out, n) : 0;
    for (; i < n; ++i) out[i] = (float)x[i];
}

// Rust float-to-integer semantics, including NaNs and out-of-range values.
__attribute__((target("avx2")))
static size_t vector_trunc(const float *x, int32_t *out, size_t n) {
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        v = _mm256_and_ps(v, _mm256_cmp_ps(v, v, _CMP_ORD_Q));
        __m256 high = _mm256_cmp_ps(v, _mm256_set1_ps(2147483648.f), _CMP_GE_OQ);
        v = _mm256_max_ps(v, _mm256_set1_ps(-2147483648.f));
        v = _mm256_andnot_ps(high, v);
        __m256i q = _mm256_blendv_epi8(_mm256_cvttps_epi32(v), _mm256_set1_epi32(INT32_MAX),
                                       _mm256_castps_si256(high));
        _mm256_storeu_si256((__m256i *)(out + i), q);
    }
    return i;
}

void ml_trunc(const float *x, int32_t *out, size_t n) {
    size_t i = ml_avx2() ? vector_trunc(x, out, n) : 0;
    for (; i < n; ++i) {
        const float v = x[i];
        if (v != v) out[i] = 0;
        else if (v >= 2147483648.f) out[i] = INT32_MAX;
        else if (v <= -2147483648.f) out[i] = INT32_MIN;
        else out[i] = (int32_t)v;
    }
}

int ml_bind(void *address, size_t bytes, int node) {
    unsigned long mask[16] = {0};
    if (node < 0 || node >= 1024 || !bytes) return EINVAL;
    mask[node / 64] = 1ul << (node % 64);
    if (syscall(SYS_mbind, address, bytes, MPOL_BIND, mask, sizeof(mask) * 8ul + 1, 0) < 0)
        return errno;
    return 0;
}

// Reopen the already validated file. Never change O_DIRECT on a caller's fd.
int ml_direct(int fd, int64_t offset, size_t size, void *dest, int node) {
    if (offset < 0 || !dest || !size || size > 131072 || node < -1) return EINVAL;
    char path[64];
    snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    int in = open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (in < 0) return errno;
    const size_t page = 4096;
    size_t lead = (size_t)offset % page;
    size_t span = (size + lead + page - 1) & ~(page - 1);
    void *buf = mmap(NULL, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    int error = buf == MAP_FAILED ? errno : 0;
    if (!error && node >= 0) error = ml_bind(buf, span, node);
    if (!error) {
        ssize_t got;
        do {
            got = pread(in, buf, span, offset - (int64_t)lead);
        } while (got < 0 && errno == EINTR);
        if (got < 0) error = errno;
        else if ((size_t)got < lead + size) error = EIO;
        else memcpy(dest, (char *)buf + lead, size);
    }
    if (buf != MAP_FAILED) munmap(buf, span);
    close(in);
    return error;
}

// Mark for removal immediately. Only inherited attachments keep the segment alive.
void *ml_shared(size_t bytes) {
    int id = shmget(IPC_PRIVATE, bytes, IPC_CREAT | 0600);
    if (id < 0) return NULL;
    void *p = shmat(id, NULL, 0);
    int saved = errno;
    if (shmctl(id, IPC_RMID, NULL) < 0) {
        int failure = errno;
        if (p != (void *)-1) shmdt(p);
        errno = failure;
        return NULL;
    }
    if (p == (void *)-1) { errno = saved; return NULL; }
    return p;
}
int ml_detach(void *p) { return shmdt(p) == 0 ? 0 : errno; }
