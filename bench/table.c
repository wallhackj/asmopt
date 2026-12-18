/* Form 2: does precomputing a function into a table beat computing it?
 *
 * The claim under test is that trading instructions for .rodata is a win.
 * Zen 1 measured IPC 4.40 on k2, so ALU slots are abundant here while memory
 * is the documented bottleneck -- a table moves work from the plentiful
 * resource to the scarce one. Two axes decide it: how expensive the replaced
 * computation is, and whether the table stays in cache.
 *
 * Both arms index by (x & mask), so they do identical address arithmetic and
 * differ only in compute-vs-load.
 */
#include <stdint.h>
#include <stddef.h>

/* cheap: two dependent ALU ops, ~2 cycles */
static inline uint64_t f_cheap(uint64_t v) { return v * 3u + 1u; }

/* medium: 64-bit multiply plus mix, ~5 cycles */
static inline uint64_t f_mul(uint64_t v) {
    v *= 0x9e3779b97f4a7c15u;
    return v ^ (v >> 29);
}

/* expensive: a 64-bit division, ~20-40 cycles on Zen 1 and NOT pipelined */
static inline uint64_t f_div(uint64_t v) {
    return (v * v + 7u) / (v | 1u);
}

uint64_t t_cheap_compute(const uint64_t *x, size_t n, uint64_t mask) {
    uint64_t a = 0;
    for (size_t i = 0; i < n; i++) a += f_cheap(x[i] & mask);
    return a;
}
uint64_t t_mul_compute(const uint64_t *x, size_t n, uint64_t mask) {
    uint64_t a = 0;
    for (size_t i = 0; i < n; i++) a += f_mul(x[i] & mask);
    return a;
}
uint64_t t_div_compute(const uint64_t *x, size_t n, uint64_t mask) {
    uint64_t a = 0;
    for (size_t i = 0; i < n; i++) a += f_div(x[i] & mask);
    return a;
}
uint64_t t_lookup(const uint64_t *x, size_t n, uint64_t mask,
                  const uint64_t *tab) {
    uint64_t a = 0;
    for (size_t i = 0; i < n; i++) a += tab[x[i] & mask];
    return a;
}

void t_fill(uint64_t *tab, size_t entries, int which) {
    for (size_t i = 0; i < entries; i++)
        tab[i] = which == 0 ? f_cheap(i) : which == 1 ? f_mul(i) : f_div(i);
}
