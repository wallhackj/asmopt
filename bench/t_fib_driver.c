/* Driver for t.om's `fib`: Fibonacci by fast doubling over Karatsuba.
 * Prints a checksum of the resulting big integer so a rewrite that changes
 * the answer cannot be timed. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include "t.h"

#ifndef PR_SET_THP_DISABLE
#define PR_SET_THP_DISABLE 41
#define PR_GET_THP_DISABLE 42
#endif

/* OMNI_HUGE=1 allocates 2 MB-aligned and asks for transparent huge pages.
 *
 * Why: at index 4.8M this program touches 62.9 MB across 36 arrays -- 15,359
 * pages of 4 KB -- while Zen 1's L2 TLB holds 2,560 entries. That is a 6x
 * over-subscription, so most limb accesses pay a page walk. With 2 MB pages
 * the same footprint is 29 entries.
 *
 * Selected by environment, not by a rebuild, so both arms are the SAME binary
 * and no codegen difference can be mistaken for the allocator's effect. */
static int use_huge = 0;
#define HUGE (2u * 1024u * 1024u)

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
    size_t bytes = n * sizeof(uint64_t);
    if (!use_huge) {
        uint64_t *p = calloc(n, sizeof *p);
        if (!p) exit(3);
        return p;
    }
    bytes = (bytes + HUGE - 1) & ~(size_t)(HUGE - 1);
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) exit(3);
    if (madvise(p, bytes, MADV_HUGEPAGE)) { /* hint only; verified below */ }
    memset(p, 0, bytes);
    return (uint64_t *)p;
}

/* How much of our memory the kernel actually backed with huge pages. madvise
 * is a HINT -- under fragmentation it silently does nothing, and measuring a
 * null without checking this would blame the idea for the kernel's refusal. */
static long anon_huge_kb(void) {
    FILE *f = fopen("/proc/self/smaps_rollup", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "AnonHugePages: %ld kB", &kb) == 1) break;
    fclose(f);
    return kb;
}

int main(int argc, char **argv) {
    uint64_t index = argc > 1 ? strtoull(argv[1], NULL, 10) : 100000;
    uint64_t iters = argc > 2 ? strtoull(argv[2], NULL, 10) : 1;
    int msb_first = argc > 3 ? atoi(argv[3]) : 1;
    if (argc > 4) LIMBS = strtoull(argv[4], NULL, 10);
    { const char *h = getenv("OMNI_HUGE"); use_huge = h && *h && *h != '0'; }
    /* This environment inherits PR_SET_THP_DISABLE=1, so madvise(MADV_HUGEPAGE)
     * succeeds and does NOTHING: the kernel reports THPeligible:0 for every
     * mapping. Clearing the per-process flag is what actually enables THP, and
     * without it a huge-page experiment measures only 4 KB pages twice. */
    if (use_huge && prctl(PR_SET_THP_DISABLE, 0, 0, 0, 0))
        fprintf(stderr, "warning: could not clear PR_SET_THP_DISABLE\n");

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

    /* Pre-touch EVERY array before timing, in both arms. calloc faults its
     * pages lazily, so without this the baseline would pay its page faults
     * inside the timed region while the huge arm paid them in memset -- and
     * the comparison would measure fault placement, not TLB pressure. */
    memset(a, 0, LIMBS * sizeof *a);
    memset(b, 0, LIMBS * sizeof *b);
    memset(u, 0, LIMBS * sizeof *u);
    memset(ac, 0, LIMBS * sizeof *ac);
    memset(p, 0, SCRATCH * sizeof *p);
    memset(q, 0, SCRATCH * sizeof *q);
    memset(s, 0, SCRATCH * sizeof *s);
    for (int i = 0; i < 32; i++) memset(sc[i], 0, SCRATCH * sizeof *sc[i]);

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
    fprintf(stderr, "fib_seconds=%.6f huge=%d anon_huge_kb=%ld\n",
            best, use_huge, anon_huge_kb());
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
