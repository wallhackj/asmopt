#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint64_t t_cheap_compute(const uint64_t *, size_t, uint64_t);
uint64_t t_mul_compute(const uint64_t *, size_t, uint64_t);
uint64_t t_div_compute(const uint64_t *, size_t, uint64_t);
uint64_t t_lookup(const uint64_t *, size_t, uint64_t, const uint64_t *);
void t_fill(uint64_t *, size_t, int);

/* usage: table_driver <cheap|mul|div> <compute|lookup> <log2_entries> <n> <iters> */
int main(int argc, char **argv) {
    if (argc != 6) { fprintf(stderr, "bad args\n"); return 2; }
    int which = !strcmp(argv[1], "cheap") ? 0 : !strcmp(argv[1], "mul") ? 1 : 2;
    int lookup = !strcmp(argv[2], "lookup");
    int bits = atoi(argv[3]);
    size_t entries = (size_t)1 << bits, mask = entries - 1;
    size_t n = strtoull(argv[4], NULL, 10), iters = strtoull(argv[5], NULL, 10);

    uint64_t *x = malloc(n * sizeof *x);
    uint64_t *tab = malloc(entries * sizeof *tab);
    if (!x || !tab) return 3;
    uint64_t s = 0x243f6a8885a308d3u;
    for (size_t i = 0; i < n; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        x[i] = s;
    }
    t_fill(tab, entries, which);

    uint64_t sum = 0;
    for (size_t t = 0; t < iters; t++) {
        sum += lookup ? t_lookup(x, n, mask, tab)
             : which == 0 ? t_cheap_compute(x, n, mask)
             : which == 1 ? t_mul_compute(x, n, mask)
             : t_div_compute(x, n, mask);
        x[t % n] += 1;      /* stop the whole call being hoisted */
    }
    printf("checksum=%016llx\n", (unsigned long long)sum);
    free(x); free(tab);
    return 0;
}
