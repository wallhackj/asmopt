/*
 * fib_mpz_1s.c - largest Fibonacci index whose GMP computation stays <= 1 s.
 *
 * Uses GMP's native mpz_fib_ui(), which is GMP's optimized MPZ Fibonacci
 * routine (binary splitting / fast-doubling over mpn operations).  A
 * hand-written mpz fast-doubling loop was measured ~2x slower on this host,
 * so the built-in algorithm is the best MPZ algorithm here.
 *
 * Timing uses CLOCK_MONOTONIC around mpz_fib_ui() only.  A final candidate is
 * accepted only when every sample of the final measurement is <= --seconds,
 * so no reported sample exceeds the time limit.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <gmp.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

/* Process exit statuses (documented in --help and on error). */
enum {
    EXIT_OK = 0,
    EXIT_VERIFY_FAILED = 1,
    EXIT_USAGE = 2,
    EXIT_OOM = 3,
    EXIT_IO = 74,
    EXIT_TIMEOUT = 124,
};

#define MAX_SAMPLES 1000
#define MAX_TOTAL_SECONDS 1000000.0

typedef struct {
    unsigned long n;
    double min;
    double median;
    double max;
} Timing;

static double global_limit = 1.0;
/* Largest index for which a completed measurement passed within the limit.
 * This is a best-known passing index, not a proven lower bound on the true
 * maximum, so the timeout report labels it accordingly. */
static volatile unsigned long best_passing_index = 0;

static double now_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(2);
    }
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int write_all_fd(int fd, const char *buf, size_t len) {
    while (len > 0) {
        ssize_t n = write(fd, buf, len);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            return -1;
        }
        if (n == 0)
            return -1;
        buf += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

/* Append a decimal unsigned long to buf[*pos]; caller ensures space. */
static void append_ulong(char *buf, size_t *pos, unsigned long v) {
    char digits[3 * sizeof(unsigned long) + 1];
    size_t i = sizeof(digits);
    if (v == 0) {
        digits[--i] = '0';
    } else {
        while (v > 0) {
            digits[--i] = (char)('0' + (v % 10));
            v /= 10;
        }
    }
    size_t n = sizeof(digits) - i;
    memcpy(buf + *pos, digits + i, n);
    *pos += n;
}

static void total_timeout_handler(int signum) {
    (void)signum;
    /* Async-signal-safe timeout report: explicit marker and best passing
     * index, then a nonzero documented timeout status (never a silent exit). */
    static const char prefix[] = "timeout=1\nbest_passing_index=";
    static const char suffix[] = "\n";
    char buf[128];
    size_t pos = 0;
    memcpy(buf + pos, prefix, sizeof(prefix) - 1);
    pos += sizeof(prefix) - 1;
    append_ulong(buf, &pos, best_passing_index);
    memcpy(buf + pos, suffix, sizeof(suffix) - 1);
    pos += sizeof(suffix) - 1;
    if (write_all_fd(STDOUT_FILENO, buf, pos) != 0)
        _exit(EXIT_IO);
    _exit(EXIT_TIMEOUT);
}


static double timed_fib_ui(unsigned long n) {
    mpz_t value;
    mpz_init(value);

    double t0 = now_seconds();
    mpz_fib_ui(value, n);
    double dt = now_seconds() - t0;

    mpz_clear(value);
    return dt;
}

static int cmp_double(const void *pa, const void *pb) {
    double a = *(const double *)pa;
    double b = *(const double *)pb;
    return (a > b) - (a < b);
}

static Timing measure(unsigned long n, int samples) {
    double *times = malloc((size_t)samples * sizeof *times);
    if (!times) {
        fprintf(stderr, "out of memory\n");
        exit(EXIT_OOM);
    }
    for (int i = 0; i < samples; ++i)
        times[i] = timed_fib_ui(n);

    qsort(times, (size_t)samples, sizeof *times, cmp_double);
    Timing t = {
        .n = n,
        .min = times[0],
        .median = times[samples / 2],
        .max = times[samples - 1],
    };
    if (t.max <= global_limit && n > best_passing_index)
        best_passing_index = n;
    free(times);
    return t;
}

static unsigned long clamp_u64_long(long double v,
                                    unsigned long lo,
                                    unsigned long hi) {
    if (v <= (long double)lo) return lo;
    if (v >= (long double)hi) return hi;
    return (unsigned long)v;
}

/* Power-law interpolation between a passing and a failing measurement. */
static unsigned long interpolate_index(unsigned long lo, double tlo,
                                       unsigned long hi, double thi,
                                       double limit) {
    if (hi <= lo + 1) return lo;
    if (tlo <= 0.0) tlo = 1e-9;

    double p = log(thi / tlo) / log((double)hi / (double)lo);
    if (!(p > 0.2 && p < 4.0))
        p = 1.585; /* Fibonacci bit-length/compute scaling estimate */

    long double target_log = (long double)lo *
        expl(((long double)log(limit / tlo)) / (long double)p);
    unsigned long guess = clamp_u64_long(target_log, lo + 1, hi - 1);

    /* Keep interpolation from hugging an endpoint; fall back to midpoint. */
    unsigned long span = hi - lo;
    if (guess <= lo + span / 16 || guess >= hi - span / 16)
        guess = lo + span / 2;
    return guess;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s [--seconds S] [--samples R] [--total-seconds T] "
            "[--index N]\n"
            "  S = per-Fibonacci computation limit in seconds (default: 1.0)\n"
            "  R = samples for final validation, 1..%d (default: 3)\n"
            "  T = total wall-clock budget in seconds, 0 disables "
            "(default: 0, max %.0f)\n"
            "  N = measure fixed Fibonacci index N R times instead of searching\n"
            "exit statuses: 0 ok, 1 result verification failed, "
            "2 usage/configuration error,\n"
            "  3 out of memory, 74 output write failure, "
            "124 total wall-clock timeout\n",
            prog, MAX_SAMPLES, MAX_TOTAL_SECONDS);
}

static int parse_double_arg(const char *text, double *out) {
    errno = 0;
    char *end = NULL;
    double v = strtod(text, &end);
    if (end == text || *end != '\0' || errno == ERANGE || !isfinite(v))
        return -1;
    *out = v;
    return 0;
}

static int parse_long_arg(const char *text, long *out) {
    errno = 0;
    char *end = NULL;
    long v = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE)
        return -1;
    *out = v;
    return 0;
}

static int parse_ulong_arg(const char *text, unsigned long *out) {
    if (!text[0] || text[0] < '0' || text[0] > '9')
        return -1;
    errno = 0;
    char *end = NULL;
    unsigned long v = strtoul(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE)
        return -1;
    *out = v;
    return 0;
}

int main(int argc, char **argv) {
    double limit = 1.0;
    double total_seconds = 0.0;
    long samples_long = 3;
    int final_samples = 3;
    int has_fixed_index = 0;
    unsigned long fixed_index = 0;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--seconds")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for --seconds\n");
                usage(argv[0]);
                return EXIT_USAGE;
            }
            if (parse_double_arg(argv[++i], &limit) != 0 ||
                    !(limit > 0.0)) {
                fprintf(stderr, "invalid --seconds value: %s\n", argv[i]);
                return EXIT_USAGE;
            }
        } else if (!strcmp(argv[i], "--samples")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for --samples\n");
                usage(argv[0]);
                return EXIT_USAGE;
            }
            if (parse_long_arg(argv[++i], &samples_long) != 0 ||
                    samples_long < 1 || samples_long > MAX_SAMPLES) {
                fprintf(stderr, "invalid --samples value: %s "
                        "(expected 1..%d)\n", argv[i], MAX_SAMPLES);
                return EXIT_USAGE;
            }
            final_samples = (int)samples_long;
        } else if (!strcmp(argv[i], "--total-seconds")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for --total-seconds\n");
                usage(argv[0]);
                return EXIT_USAGE;
            }
            if (parse_double_arg(argv[++i], &total_seconds) != 0 ||
                    total_seconds < 0.0 ||
                    total_seconds > MAX_TOTAL_SECONDS) {
                fprintf(stderr, "invalid --total-seconds value: %s\n",
                        argv[i]);
                return EXIT_USAGE;
            }
        } else if (!strcmp(argv[i], "--index")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for --index\n");
                usage(argv[0]);
                return EXIT_USAGE;
            }
            if (parse_ulong_arg(argv[++i], &fixed_index) != 0) {
                fprintf(stderr, "invalid --index value: %s\n", argv[i]);
                return EXIT_USAGE;
            }
            has_fixed_index = 1;
        } else {
            fprintf(stderr, "unknown or incomplete option: %s\n", argv[i]);
            usage(argv[0]);
            return EXIT_USAGE;
        }
    }

    global_limit = limit;
    best_passing_index = 0;

    if (total_seconds > 0.0) {
        struct sigaction sa;
        memset(&sa, 0, sizeof(sa));
        sa.sa_handler = total_timeout_handler;
        sigemptyset(&sa.sa_mask);
        if (sigaction(SIGTERM, &sa, NULL) != 0 ||
                sigaction(SIGALRM, &sa, NULL) != 0) {
            perror("sigaction");
            return EXIT_USAGE;
        }
        struct itimerval timer;
        memset(&timer, 0, sizeof(timer));
        double whole = floor(total_seconds);
        double frac = total_seconds - whole;
        time_t secs = (time_t)whole;
        long usec = (long)llround(frac * 1000000.0);
        if (usec >= 1000000L) {
            secs += 1;
            usec -= 1000000L;
        }
        timer.it_interval.tv_sec = 0;
        timer.it_interval.tv_usec = 0;
        timer.it_value.tv_sec = secs;
        timer.it_value.tv_usec = (suseconds_t)usec;
        if (setitimer(ITIMER_REAL, &timer, NULL) != 0) {
            perror("setitimer");
            return EXIT_USAGE;
        }
    }

    if (!has_fixed_index && timed_fib_ui(0) > limit) {
        fprintf(stderr, "even F(0) exceeds the limit\n");
        return EXIT_USAGE;
    }

    unsigned long n;
    Timing final_tm;
    unsigned long ceiling;
    double ceiling_time;
    if (has_fixed_index) {
        final_tm = measure(fixed_index, final_samples);
        n = fixed_index;
        ceiling = fixed_index;
        ceiling_time = final_tm.max;
    } else {
    /* Find an initial [lo <= limit < hi] bracket. */
    unsigned long lo = 0;
    Timing tlo = { .n = 0, .min = 0.0, .median = 0.0, .max = 0.0 };
    unsigned long hi = 1024;
    Timing thi;
    for (;;) {
        thi = measure(hi, 1);
        if (thi.min > limit)
            break;
        lo = hi;
        tlo = thi;
        if (hi > UINT64_MAX / 2) {
            fprintf(stderr, "index overflow\n");
            return EXIT_USAGE;
        }
        hi *= 2;
    }

    ceiling = hi;
    ceiling_time = thi.min;

    /* Fast single-sample interpolation gets close to the boundary. */
    for (int iter = 0; iter < 5 && hi > lo + 1; ++iter) {
        unsigned long cand = interpolate_index(lo, tlo.min, hi, thi.min, limit);
        Timing tc = measure(cand, 1);
        if (tc.min <= limit) {
            lo = cand;
            tlo = tc;
        } else {
            hi = cand;
            thi = tc;
            ceiling = cand;
            ceiling_time = tc.min;
        }
    }

    /* Robust phase: every accepted candidate must pass all samples <= limit. */
    unsigned long low = lo > 50 ? lo - lo / 50 : lo; /* start ~2% below */
    Timing low_t = measure(low, final_samples);
    while (low_t.max > limit && low > 0) {
        ceiling = low;
        ceiling_time = low_t.max;
        double ratio = limit / low_t.max;
        double target = pow(ratio, 1.0 / 1.585);
        unsigned long step = (unsigned long)(
            (double)low * (1.0 - target) * 1.25);
        if (step < 1) step = 1;
        low = low > step ? low - step : 0;
        low_t = measure(low, final_samples);
    }

    unsigned long high = hi; /* single-sample failure => at least one > limit */
    Timing high_t = measure(high, final_samples);
    if (high_t.max <= limit) {
        /* Noise made the old upper bracket pass; probe slightly higher. */
        low = high;
        low_t = high_t;
        do {
            unsigned long step = high / 20;
            if (step < 1) step = 1;
            if (high > UINT64_MAX - step) {
                fprintf(stderr, "index overflow\n");
                return EXIT_USAGE;
            }
            high += step;
            high_t = measure(high, final_samples);
        } while (high_t.max <= limit);
    }
    ceiling = high;
    ceiling_time = high_t.max;

    for (int iter = 0; iter < 4 && high > low + 1; ++iter) {
        unsigned long cand = interpolate_index(
            low, low_t.median, high, high_t.median, limit);
        Timing tc = measure(cand, final_samples);
        if (tc.max <= limit) {
            low = cand;
            low_t = tc;
        } else {
            high = cand;
            high_t = tc;
            ceiling = cand;
            ceiling_time = tc.max;
        }
    }

    n = low;
    final_tm = low_t;
    }

    if (final_tm.n != n) {
        fprintf(stderr, "internal error: accepted index mismatch\n");
        return EXIT_VERIFY_FAILED;
    }

    /* Obtain and verify the actual number properties for the accepted index.
     * mpz_fib2_ui returns (F(n), F(n-1)); Cassini's identity
     * F(n)^2 - F(n-1)*F(n+1) = (-1)^(n-1), with F(n+1)=F(n-1)+F(n),
     * independently checks that the result is Fibonacci(n) for the reported
     * index. */
    mpz_t result, prev, next, lhs, rhs;
    mpz_inits(result, prev, next, lhs, rhs, NULL);
    double result_t0 = now_seconds();
    mpz_fib2_ui(result, prev, n);
    double result_dt = now_seconds() - result_t0;
    mpz_add(next, prev, result);
    mpz_mul(lhs, result, result);
    mpz_mul(rhs, prev, next);
    mpz_sub(lhs, lhs, rhs);
    int cassini_ok = (n == 0) ? (mpz_cmp_ui(result, 0) == 0)
                     : (n % 2 == 1) ? (mpz_cmp_ui(lhs, 1) == 0)
                                    : (mpz_cmp_si(lhs, -1) == 0);
    if (!cassini_ok) {
        fprintf(stderr, "result verification failed for index %lu\n", n);
        mpz_clears(result, prev, next, lhs, rhs, NULL);
        return EXIT_VERIFY_FAILED;
    }
    mpz_clear(prev);
    mpz_clear(next);
    mpz_clear(lhs);
    mpz_clear(rhs);

    size_t bits = mpz_sizeinbase(result, 2);
    size_t digits = mpz_sizeinbase(result, 10);
    if (digits > 1) {
        mpz_t p10;
        mpz_init(p10);
        mpz_ui_pow_ui(p10, 10, digits - 1);
        if (mpz_cmp(result, p10) < 0)
            digits--;
        mpz_clear(p10);
    }
    size_t limbs = mpz_size(result);
    unsigned long low64 = mpz_get_ui(result);
    mpz_clear(result);

    printf("mode=%s\n", has_fixed_index ? "fixed" : "find");
    printf("algorithm=mpz_fib_ui\n");
    printf("gmp_version=%s\n", gmp_version);
    printf("limit_seconds=%.6f\n", limit);
    printf("samples=%d\n", final_samples);
    printf("max_index=%lu\n", n);
    printf("fib_seconds_min=%.9f\n", final_tm.min);
    printf("fib_seconds_median=%.9f\n", final_tm.median);
    printf("fib_seconds_max=%.9f\n", final_tm.max);
    printf("result_seconds=%.9f\n", result_dt);
    printf("ceiling_index=%lu\n", ceiling);
    printf("ceiling_seconds=%.9f\n", ceiling_time);
    printf("fib_bits=%zu\n", bits);
    printf("fib_digits=%zu\n", digits);
    printf("fib_limbs=%zu\n", limbs);
    printf("fib_low64=%lu\n", low64);
    if (fflush(stdout) != 0 || ferror(stdout)) {
        fprintf(stderr, "failed to write results to stdout\n");
        return EXIT_IO;
    }
    return EXIT_OK;
}
