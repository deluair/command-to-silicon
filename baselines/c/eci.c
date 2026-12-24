#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <maritime_chokepoint_matrix.bin>\n", argv[0]);
        return 1;
    }

    FILE *fp = fopen(argv[1], "rb");
    if (!fp) {
        fprintf(stderr, "Failed to open %s\n", argv[1]);
        return 2;
    }

    char magic[8];
    uint64_t R = 0;
    uint64_t C = 0;
    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, "C2SECI01", 8) != 0 ||
        fread(&R, sizeof(uint64_t), 1, fp) != 1 ||
        fread(&C, sizeof(uint64_t), 1, fp) != 1 || R == 0 || C == 0) {
        fprintf(stderr, "Invalid C2SECI01 header\n");
        fclose(fp);
        return 3;
    }

    size_t rc = (size_t)R * (size_t)C;
    size_t rr = (size_t)R * (size_t)R;
    double *X = (double *)malloc(rc * sizeof(double));
    double *M = (double *)calloc(rc, sizeof(double));
    double *Mt = (double *)calloc(rr, sizeof(double));
    double *rs = (double *)calloc((size_t)R, sizeof(double));
    double *cs = (double *)calloc((size_t)C, sizeof(double));
    double *kc = (double *)calloc((size_t)R, sizeof(double));
    double *kp = (double *)calloc((size_t)C, sizeof(double));
    double *v = (double *)malloc((size_t)R * sizeof(double));
    double *w = (double *)malloc((size_t)R * sizeof(double));

    if (!X || !M || !Mt || !rs || !cs || !kc || !kp || !v || !w) {
        fprintf(stderr, "Out of memory\n");
        free(X); free(M); free(Mt); free(rs); free(cs);
        free(kc); free(kp); free(v); free(w);
        fclose(fp);
        return 4;
    }

    if (fread(X, sizeof(double), rc, fp) != rc) {
        fprintf(stderr, "Short read\n");
        free(X); free(M); free(Mt); free(rs); free(cs);
        free(kc); free(kp); free(v); free(w);
        fclose(fp);
        return 5;
    }
    fclose(fp);

    double total = 0.0;
    for (uint64_t i = 0; i < R; ++i) {
        for (uint64_t j = 0; j < C; ++j) {
            double val = X[i * C + j];
            rs[i] += val;
            cs[j] += val;
            total += val;
        }
    }

    uint64_t active_rca = 0;
    for (uint64_t i = 0; i < R; ++i) {
        for (uint64_t j = 0; j < C; ++j) {
            if (rs[i] > 0.0 && cs[j] > 0.0 && total > 0.0) {
                double rca = (X[i * C + j] / rs[i]) / (cs[j] / total);
                if (rca >= 1.0) {
                    M[i * C + j] = 1.0;
                    kc[i] += 1.0;
                    kp[j] += 1.0;
                    active_rca++;
                }
            }
        }
    }

    /* M_tilde[i][k] = sum_j (M[i][j] * M[k][j]) / (kc[i] * kp[j]) */
    for (uint64_t i = 0; i < R; ++i) {
        if (kc[i] <= 0.0) continue;
        for (uint64_t k = 0; k < R; ++k) {
            double acc = 0.0;
            for (uint64_t j = 0; j < C; ++j) {
                if (kp[j] > 0.0) {
                    acc += (M[i * C + j] * M[k * C + j]) / (kc[i] * kp[j]);
                }
            }
            Mt[i * R + k] = acc;
        }
    }

    /* 80 deflated power iterations starting from v[i] = (i+1)/R - mean */
    double mv = 0.0;
    for (uint64_t i = 0; i < R; ++i) {
        v[i] = (double)(i + 1) / (double)R;
        mv += v[i];
    }
    mv /= (double)R;
    for (uint64_t i = 0; i < R; ++i) {
        v[i] -= mv;
    }

    for (int iter = 0; iter < 80; ++iter) {
        double mw = 0.0;
        for (uint64_t i = 0; i < R; ++i) {
            double acc = 0.0;
            for (uint64_t k = 0; k < R; ++k) {
                acc += Mt[i * R + k] * v[k];
            }
            w[i] = acc;
            mw += acc;
        }
        mw /= (double)R;
        double norm2 = 0.0;
        for (uint64_t i = 0; i < R; ++i) {
            w[i] -= mw;
            norm2 += w[i] * w[i];
        }
        double norm = sqrt(norm2);
        if (norm > 0.0) {
            for (uint64_t i = 0; i < R; ++i) {
                v[i] = w[i] / norm;
            }
        }
    }

    double mean_e = 0.0;
    for (uint64_t i = 0; i < R; ++i) {
        mean_e += v[i];
    }
    mean_e /= (double)R;
    double var_e = 0.0;
    for (uint64_t i = 0; i < R; ++i) {
        double d = v[i] - mean_e;
        var_e += d * d;
    }
    double std_e = sqrt(var_e / (double)R);

    printf("R=%llu\n", (unsigned long long)R);
    printf("C=%llu\n", (unsigned long long)C);
    printf("ACTIVE_RCA=%llu\n", (unsigned long long)active_rca);
    for (uint64_t i = 0; i < R; ++i) {
        double z = (std_e > 0.0) ? ((v[i] - mean_e) / std_e) : 0.0;
        printf("ECI_%llu=%.15f\n", (unsigned long long)i, z);
    }

    free(X); free(M); free(Mt); free(rs); free(cs);
    free(kc); free(kp); free(v); free(w);
    return 0;
}
