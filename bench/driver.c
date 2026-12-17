/* Harness subject: run one kernel `iters` times and print a checksum.
 *
 * The checksum is what `measure` verifies before timing. It folds in every
 * return value, so a rewrite that computes the wrong answer cannot be timed.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint64_t k1_chain(const uint64_t *a, size_t n);
uint64_t k2_ilp(const uint64_t *a, size_t n);
uint64_t k3_gather(const uint64_t *a, const uint32_t *idx, size_t n);
uint64_t k4_gather_staged(const uint64_t *a, const uint32_t *idx, size_t n);

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: driver <kernel> <n> <iters>\n"); return 2; }
    const char *which = argv[1];
    size_t n = strtoull(argv[2], NULL, 10);
    size_t iters = strtoull(argv[3], NULL, 10);

    uint64_t *a = malloc(n * sizeof *a);
    uint32_t *idx = malloc(n * sizeof *idx);
    if (!a || !idx) return 3;
    /* Deterministic data: the checksum must not depend on the run. */
    uint64_t x = 0x243f6a8885a308d3u;
    for (size_t i = 0; i < n; i++) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        a[i] = x;
        idx[i] = (uint32_t)(x % n);
    }

    uint64_t sum = 0;
    for (size_t t = 0; t < iters; t++) {
        if (!strcmp(which, "k1")) sum += k1_chain(a, n);
        else if (!strcmp(which, "k2")) sum += k2_ilp(a, n);
        else if (!strcmp(which, "k3")) sum += k3_gather(a, idx, n);
        else if (!strcmp(which, "k4")) sum += k4_gather_staged(a, idx, n);
        else { fprintf(stderr, "unknown kernel %s\n", which); return 2; }
        a[t % n] += 1;  /* defeat loop-invariant hoisting of the whole call */
    }
    printf("checksum=%016llx\n", (unsigned long long)sum);
    free(a); free(idx);
    return 0;
}
