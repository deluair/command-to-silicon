#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define HIST_BINS 32768

static uint64_t rng_s[4] = {
    0x9E3779B97F4A7C15ULL,
    0xBF58476D1CE4E5B9ULL,
    0x94D049BB133111EBULL,
    0x369DEA0F31A53F85ULL,
};

static inline uint64_t rotl(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t xoshiro256pp(void) {
    uint64_t result = rotl(rng_s[0] + rng_s[3], 23) + rng_s[0];
    uint64_t t = rng_s[1] << 17;
    rng_s[2] ^= rng_s[0];
    rng_s[3] ^= rng_s[1];
    rng_s[1] ^= rng_s[2];
    rng_s[0] ^= rng_s[3];
    rng_s[2] ^= t;
    rng_s[3] = rotl(rng_s[3], 45);
    return result;
}

static inline double next_sym_unit(void) {
    /* Uniform double in [-1, 1) from top 53 bits */
    double u = (double)(xoshiro256pp() >> 11) * (1.0 / 9007199254740992.0);
    return 2.0 * u - 1.0;
}

int main(int argc, char **argv) {
    uint64_t n_paths = 10000000ULL;
    if (argc >= 2) {
        n_paths = strtoull(argv[1], NULL, 10);
        if (n_paths == 0) {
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

    uint64_t *hist = (uint64_t *)calloc(HIST_BINS, sizeof(uint64_t));
    if (!hist) {
        fprintf(stderr, "Out of memory\n");
        return 2;
    }

    double sum_st = 0.0;
    double sum_st2 = 0.0;
    uint64_t i = 0;

    while (i < n_paths) {
        double u1, u2, s;
        do {
            u1 = next_sym_unit();
            u2 = next_sym_unit();
            s = u1 * u1 + u2 * u2;
        } while (s <= 0.0 || s >= 1.0);

        double f = sqrt(-2.0 * log(s) / s);
        double z1 = u1 * f;
        double st1 = S0 * exp(drift + vol * z1);
        sum_st += st1;
        sum_st2 += st1 * st1;
        double loss1 = S0 - st1;
        int bin1 = (loss1 > 0.0) ? (int)(loss1 * 100.0) : 0;
        if (bin1 >= HIST_BINS) bin1 = HIST_BINS - 1;
        hist[bin1]++;
        i++;

        if (i < n_paths) {
            double z2 = u2 * f;
            double st2 = S0 * exp(drift + vol * z2);
            sum_st += st2;
            sum_st2 += st2 * st2;
            double loss2 = S0 - st2;
            int bin2 = (loss2 > 0.0) ? (int)(loss2 * 100.0) : 0;
            if (bin2 >= HIST_BINS) bin2 = HIST_BINS - 1;
            hist[bin2]++;
            i++;
        }
    }

    double mean_st = sum_st / (double)n_paths;
    double var_st = (sum_st2 / (double)n_paths) - (mean_st * mean_st);
    double std_st = sqrt(var_st > 0.0 ? var_st : 0.0);

    uint64_t tail_target = n_paths / 100ULL;
    if (tail_target == 0) tail_target = 1ULL;
    uint64_t cum = 0;
    double tail_loss_sum = 0.0;
    double var_99 = 0.0;

    for (int b = HIST_BINS - 1; b >= 0; --b) {
        uint64_t count = hist[b];
        if (count == 0) continue;
        double loss_val = (double)b * 0.01;
        if (cum + count >= tail_target) {
            uint64_t take = tail_target - cum;
            tail_loss_sum += (double)take * loss_val;
            var_99 = loss_val;
            cum = tail_target;
            break;
        }
        tail_loss_sum += (double)count * loss_val;
        cum += count;
    }
    double cvar_99 = tail_loss_sum / (double)cum;

    printf("N_PATHS=%llu\n", (unsigned long long)n_paths);
    printf("MEAN_ST=%.9f\n", mean_st);
    printf("STD_ST=%.9f\n", std_st);
    printf("VAR_99=%.9f\n", var_99);
    printf("CVAR_99=%.9f\n", cvar_99);

    free(hist);
    return 0;
}
