#include <stdint.h>
#include <stddef.h>

/* k1: a serial latency chain -- each multiply-add depends on the previous.
   Out-of-order hardware cannot hide this; only the chain length matters. */
uint64_t k1_chain(const uint64_t *a, size_t n) {
    uint64_t acc = 1;
    for (size_t i = 0; i < n; i++) acc = acc * 6364136223846793005u + a[i];
    return acc;
}

/* k2: four independent accumulators -- instruction-level parallelism is
   available and a wide out-of-order core should already be finding it. */
uint64_t k2_ilp(const uint64_t *a, size_t n) {
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (size_t i = 0; i + 3 < n; i += 4) {
        s0 += a[i] ^ 0x9e3779b97f4a7c15u;
        s1 += a[i + 1] * 3u;
        s2 ^= a[i + 2] + 0x165667b19e3779f9u;
        s3 += a[i + 3] | 1u;
    }
    return s0 ^ s1 ^ s2 ^ s3;
}

/* k3: pointer-chase-free but cache-missing gather -- independent loads whose
   issue order decides how many misses are in flight at once. */
uint64_t k3_gather(const uint64_t *a, const uint32_t *idx, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; i++) acc += a[idx[i]];
    return acc;
}

/* k4: k3's gather, but with the loads staged in batches of 8 so independent
   misses can be in flight at once. Same work, same answer, same instruction
   mix -- only the ORDER of the loads differs. This is the one scheduling
   transform an out-of-order core cannot do for you: it is bounded by the
   reorder-buffer window, and staging moves loads across that horizon. */
uint64_t k4_gather_staged(const uint64_t *a, const uint32_t *idx, size_t n) {
    uint64_t acc = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint32_t i0 = idx[i + 0], i1 = idx[i + 1], i2 = idx[i + 2], i3 = idx[i + 3];
        uint32_t i4 = idx[i + 4], i5 = idx[i + 5], i6 = idx[i + 6], i7 = idx[i + 7];
        uint64_t v0 = a[i0], v1 = a[i1], v2 = a[i2], v3 = a[i3];
        uint64_t v4 = a[i4], v5 = a[i5], v6 = a[i6], v7 = a[i7];
        acc += v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7;
    }
    for (; i < n; i++) acc += a[idx[i]];
    return acc;
}
