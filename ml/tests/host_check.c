// SPDX-License-Identifier: Apache-2.0
#include <assert.h>
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

int ml_dot(const uint8_t *, const int8_t *, size_t, int64_t *, int);
int ml_qlinear(const uint8_t *, const int8_t *, int64_t *, size_t, size_t, size_t);
void ml_trunc(const float *, int32_t *, size_t);
void ml_cast(const int32_t *, float *, size_t);

int main(void) {
    const size_t count = 524357;
    uint8_t *a = malloc(count);
    int8_t *b = malloc(count);
    assert(a && b);
    int64_t sum = 0, expected = 0;
    for (size_t i = 0; i < count; ++i) {
        a[i] = (uint8_t)(i * 13);
        b[i] = (int8_t)(i * 7);
        expected += (int64_t)a[i] * b[i];
    }
    assert(ml_dot(a, b, count, &sum, 1) >= 0 && sum == expected);
    assert(ml_qlinear(a, b, &sum, 1, 1, count) == 0 && sum == expected);
    assert(ml_qlinear(a, b, &sum, 1, 1, SIZE_MAX) == EOVERFLOW);
    assert(ml_qlinear(a, b, &sum, SIZE_MAX, 1, 1) == EOVERFLOW);
    assert(ml_qlinear(a, b, &sum, 1, SIZE_MAX, 1) == EOVERFLOW);
    assert(ml_qlinear(NULL, b, &sum, 1, 1, 1) == EINVAL);
    assert(ml_dot(NULL, b, 1, &sum, 1) == -EINVAL);
    assert(ml_dot(a, b, SIZE_MAX, &sum, 1) == -EINVAL);
    assert(ml_dot(a, b, count, &sum, 2) >= 0 && sum == expected);
    free(a);
    free(b);
    int32_t x[] = {INT32_MIN, 1, -1, 0, 16777217, INT32_MAX, -16777219, 17, -83};
    float out[9];
    ml_cast(x, out, 9);
    int32_t back[9];
    ml_trunc(out, back, 9);
    assert(back[0] == INT32_MIN && back[5] == INT32_MAX && back[8] == -83);
    for (size_t i = 0; i < 9; ++i) assert(out[i] == (float)x[i]);
}
