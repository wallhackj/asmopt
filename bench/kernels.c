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
