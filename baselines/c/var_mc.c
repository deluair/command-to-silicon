#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIST_BINS 32768

typedef struct {
    uint64_t count;
    double loss_sum;
} HistBin;

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

/* Strict IEEE-754 polynomial ln(s) matching silicon_var (<5e-13 error, zero -ffast-math). */
static inline double fast_ln_ieee(double s) {
    uint64_t bits;
    memcpy(&bits, &s, sizeof(bits));
    int64_t e = (int64_t)(bits >> 52) - 1023;
    uint64_t mbits = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m;
    memcpy(&m, &mbits, sizeof(m));
    if (m > 1.4142135623730950488) {
        m *= 0.5;
        e += 1;
    }
    double t = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    double p = 1.0 / 13.0;
    p = fma(p, t2, 1.0 / 11.0);
    p = fma(p, t2, 1.0 / 9.0);
    p = fma(p, t2, 1.0 / 7.0);
    p = fma(p, t2, 1.0 / 5.0);
    p = fma(p, t2, 1.0 / 3.0);
    p = fma(p, t2, 1.0);
    return fma((double)e, 0.693147180559945309417232121458176568, 2.0 * t * p);
}

/* Strict IEEE-754 range-reduced degree-10 Horner exp(x) matching silicon_var (<3e-13 error). */
static inline double fast_exp_ieee(double x) {
    const double INV_LN2 = 1.442695040888963407359924681001892137;
    const double LN2 = 0.693147180559945309417232121458176568;
    int64_t k = llround(x * INV_LN2);
    if (k > 1000) k = 1000;
    if (k < -1000) k = -1000;
    double r = fma(-(double)k, LN2, x);
    double p = 1.0 / 3628800.0;
    p = fma(p, r, 1.0 / 362880.0);
    p = fma(p, r, 1.0 / 40320.0);
    p = fma(p, r, 1.0 / 5040.0);
    p = fma(p, r, 1.0 / 720.0);
    p = fma(p, r, 1.0 / 120.0);
    p = fma(p, r, 1.0 / 24.0);
    p = fma(p, r, 1.0 / 6.0);
    p = fma(p, r, 0.5);
    p = fma(p, r, 1.0);
    p = fma(p, r, 1.0);
    uint64_t sbits = (uint64_t)(k + 1023) << 52;
    double scale;
    memcpy(&scale, &sbits, sizeof(scale));
    return p * scale;
}

int main(int argc, char **argv) {
    uint64_t n_paths = 10000000ULL;
    if (argc >= 2) {
        const char *arg = argv[1];
        if (arg[0] == '\0' || arg[0] < '0' || arg[0] > '9') {
            fprintf(stderr, "Invalid n_paths\n");
            return 1;
        }
        errno = 0;
        char *end = NULL;
        n_paths = strtoull(arg, &end, 10);
        if (errno != 0 || end == arg || *end != '\0' || n_paths == 0 || n_paths > 1000000000000000ULL) {
            fprintf(stderr, "Invalid n_paths\n");
            return 1;
        }
    }

    const double S0 = 100.0;
    const double mu = 0.08;
    const double sigma = 0.25;
    const double T = 1.0;
    const double drift = (mu - 0.5 * sigma * sigma) * T;
    const double vol = sigma * sqrt(T);
    const double TWO_M52 = 0x1p-52;

    HistBin *restrict hist = (HistBin *)calloc(HIST_BINS, sizeof(HistBin));
    if (!hist) {
        fprintf(stderr, "Out of memory\n");
        return 2;
    }

    uint64_t s0 = 0x9E3779B97F4A7C15ULL;
    uint64_t s1 = 0xBF58476D1CE4E5B9ULL;
    uint64_t s2 = 0x94D049BB133111EBULL;
    uint64_t s3 = 0x369DEA0F31A53F85ULL;

    double sum_st = 0.0;
    double sum_st2 = 0.0;
    uint64_t rem = n_paths;

    while (rem > 0) {
        double u1, u2, s;
        for (;;) {
            uint64_t r1 = rotl64(s0 + s3, 23) + s0;
            uint64_t t1 = s1 << 17;
            s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3; s2 ^= t1; s3 = rotl64(s3, 45);
            u1 = fma((double)(r1 >> 11), TWO_M52, -1.0);

            uint64_t r2 = rotl64(s0 + s3, 23) + s0;
            uint64_t t2 = s1 << 17;
            s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3; s2 ^= t2; s3 = rotl64(s3, 45);
            u2 = fma((double)(r2 >> 11), TWO_M52, -1.0);

            s = fma(u2, u2, u1 * u1);
            if (s > 1e-300 && s < 1.0) break;
        }

        double f = sqrt(-2.0 * fast_ln_ieee(s) / s);
        double x0 = fma(u1 * f, vol, drift);
        double x1 = fma(u2 * f, vol, drift);
        double st0 = S0 * fast_exp_ieee(x0);
        double st1 = S0 * fast_exp_ieee(x1);

        sum_st += st0;
        sum_st2 = fma(st0, st0, sum_st2);
        double l0 = S0 - st0;
        int64_t b0 = (int64_t)floor((l0 + 200.0) * 100.0);
        if (b0 < 0) b0 = 0;
        else if (b0 >= HIST_BINS) b0 = HIST_BINS - 1;
        hist[b0].count++;
        hist[b0].loss_sum += l0;
        if (--rem == 0) break;

        sum_st += st1;
        sum_st2 = fma(st1, st1, sum_st2);
        double l1 = S0 - st1;
        int64_t b1 = (int64_t)floor((l1 + 200.0) * 100.0);
        if (b1 < 0) b1 = 0;
        else if (b1 >= HIST_BINS) b1 = HIST_BINS - 1;
        hist[b1].count++;
        hist[b1].loss_sum += l1;
        --rem;
    }

    double mean_st = sum_st / (double)n_paths;
    double var_st = fma(-mean_st, mean_st, sum_st2 / (double)n_paths);
    double std_st = sqrt(var_st > 0.0 ? var_st : 0.0);

    uint64_t tail_target = n_paths / 100ULL;
    if (tail_target == 0) tail_target = 1ULL;
    uint64_t cum = 0;
    double tail_loss_sum = 0.0;
    int var_bin = 0;

    for (int b = HIST_BINS - 1; b >= 0; --b) {
        uint64_t cnt = hist[b].count;
        if (cnt == 0) continue;
        if (cum + cnt >= tail_target) {
            uint64_t need = tail_target - cum;
            tail_loss_sum += hist[b].loss_sum * ((double)need / (double)cnt);
            var_bin = b;
            break;
        }
        tail_loss_sum += hist[b].loss_sum;
        cum += cnt;
    }
    double var_99 = ((double)var_bin / 100.0) - 200.0;
    double cvar_99 = tail_loss_sum / (double)tail_target;

    printf("N_PATHS=%llu\n", (unsigned long long)n_paths);
    printf("MEAN_ST=%.9f\n", mean_st);
    printf("STD_ST=%.9f\n", std_st);
    printf("VAR_99=%.9f\n", var_99);
    printf("CVAR_99=%.9f\n", cvar_99);

    free(hist);
    return 0;
}
