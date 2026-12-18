/* Driver for t.om's `fib`: Fibonacci by fast doubling over Karatsuba.
 * Prints a checksum of the resulting big integer so a rewrite that changes
 * the answer cannot be timed. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "t.h"

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* limbs is a runtime argument: fib(n) needs n*6942/320000+4 limbs of 32 bits,
   so exploring large n means allocating for it. Karatsuba needs every split
   even, so keep it a multiple of 256 as fib() itself does. */
static size_t LIMBS = 2048;
#define SCRATCH (2 * LIMBS + 64)

static uint64_t *z(size_t n) {
    uint64_t *p = calloc(n, sizeof *p);
    if (!p) exit(3);
    return p;
}

int main(int argc, char **argv) {
    uint64_t index = argc > 1 ? strtoull(argv[1], NULL, 10) : 100000;
    uint64_t iters = argc > 2 ? strtoull(argv[2], NULL, 10) : 1;
    int msb_first = argc > 3 ? atoi(argv[3]) : 1;
    if (argc > 4) LIMBS = strtoull(argv[4], NULL, 10);

    /* binary expansion of `index` */
    uint64_t bitbuf[64];
    uint64_t nbits = 0;
    for (uint64_t v = index; v; v >>= 1) bitbuf[nbits++] = v & 1;
    if (msb_first)
        for (uint64_t i = 0; i < nbits / 2; i++) {
            uint64_t t = bitbuf[i]; bitbuf[i] = bitbuf[nbits - 1 - i];
            bitbuf[nbits - 1 - i] = t;
        }

    uint64_t *bits = z(nbits ? nbits : 1);
    memcpy(bits, bitbuf, (nbits ? nbits : 1) * sizeof *bits);

    uint64_t *a = z(LIMBS), *b = z(LIMBS), *u = z(LIMBS), *ac = z(LIMBS);
    uint64_t *p = z(SCRATCH), *q = z(SCRATCH), *s = z(SCRATCH);
    uint64_t *sc[32];
    for (int i = 0; i < 32; i++) sc[i] = z(SCRATCH);

    uint64_t sum = 0;
    double best = 1e9;
    for (uint64_t t = 0; t < iters; t++) {
        double t0 = now();
        memset(a, 0, LIMBS * sizeof *a);
        memset(b, 0, LIMBS * sizeof *b);
        om_fib(nbits, bits, LIMBS, a, b, u, ac, p, q, s,
               sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7],
               sc[8], sc[9], sc[10], sc[11], sc[12], sc[13], sc[14], sc[15],
               sc[16], sc[17], sc[18], sc[19], sc[20], sc[21], sc[22], sc[23],
               sc[24], sc[25], sc[26], sc[27], sc[28], sc[29], sc[30], sc[31],
               (int64_t)(nbits ? nbits : 1), LIMBS, SCRATCH,
               SCRATCH, SCRATCH, SCRATCH, SCRATCH, SCRATCH, SCRATCH, SCRATCH,
               SCRATCH, SCRATCH, SCRATCH, SCRATCH, SCRATCH, SCRATCH, SCRATCH,
               SCRATCH, SCRATCH, SCRATCH, SCRATCH, SCRATCH, SCRATCH, SCRATCH,
               SCRATCH, SCRATCH, SCRATCH, SCRATCH, SCRATCH, SCRATCH, SCRATCH,
               SCRATCH, SCRATCH, SCRATCH, SCRATCH);
        double dt = now() - t0;
        if (dt < best) best = dt;
        for (size_t i = 0; i < LIMBS; i++) sum = sum * 1000003u + a[i];
    }
    fprintf(stderr, "fib_seconds=%.6f\n", best);
    printf("checksum=%016llx\n", (unsigned long long)sum);
    if (getenv("OMNI_SHOW")) {
        int hi = (int)LIMBS - 1;
        while (hi > 0 && !a[hi]) hi--;
        printf("limbs=%d a[0..3]=%llu,%llu,%llu,%llu\n", hi + 1,
               (unsigned long long)a[0], (unsigned long long)a[1],
               (unsigned long long)a[2], (unsigned long long)a[3]);
    }
    return 0;
}
