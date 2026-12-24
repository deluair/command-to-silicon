#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void kahan_add(double *sum, double *comp, double val) {
    double y = val - *comp;
    double t = *sum + y;
    *comp = (t - *sum) - y;
    *sum = t;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <portwatch_80k.bin>\n", argv[0]);
        return 1;
    }

    FILE *fp = fopen(argv[1], "rb");
    if (!fp) {
        fprintf(stderr, "Failed to open %s\n", argv[1]);
        return 2;
    }

    char magic[8];
    uint64_t n_rows = 0;
    uint64_t k = 0;
    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, "C2SOLS01", 8) != 0 ||
        fread(&n_rows, sizeof(uint64_t), 1, fp) != 1 ||
        fread(&k, sizeof(uint64_t), 1, fp) != 1 || k != 6) {
        fprintf(stderr, "Invalid C2SOLS01 header\n");
        fclose(fp);
        return 3;
    }

    size_t stride = (size_t)k + 1;
    size_t total = (size_t)n_rows * stride;
    double *data = (double *)malloc(total * sizeof(double));
    if (!data) {
        fprintf(stderr, "Out of memory\n");
        fclose(fp);
        return 4;
    }
    if (fread(data, sizeof(double), total, fp) != total) {
        fprintf(stderr, "Short read\n");
        free(data);
        fclose(fp);
        return 5;
    }
    fclose(fp);

    double xtx[6][6] = {{0.0}};
    double xtx_c[6][6] = {{0.0}};
    double xty[6] = {0.0};
    double xty_c[6] = {0.0};
    double sum_y = 0.0;
    double sum_y_c = 0.0;

    for (uint64_t i = 0; i < n_rows; ++i) {
        const double *row = data + i * stride;
        double y = row[6];
        kahan_add(&sum_y, &sum_y_c, y);
        for (int r = 0; r < 6; ++r) {
            double xr = row[r];
            kahan_add(&xty[r], &xty_c[r], xr * y);
            for (int c = r; c < 6; ++c) {
                kahan_add(&xtx[r][c], &xtx_c[r][c], xr * row[c]);
            }
        }
    }
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < r; ++c) {
            xtx[r][c] = xtx[c][r];
        }
    }

    /* Gaussian elimination with partial pivoting on [X'X | X'y] */
    double aug[6][7];
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) {
            aug[r][c] = xtx[r][c];
        }
        aug[r][6] = xty[r];
    }

    for (int i = 0; i < 6; ++i) {
        int piv = i;
        double max_abs = fabs(aug[i][i]);
        for (int r = i + 1; r < 6; ++r) {
            double a = fabs(aug[r][i]);
            if (a > max_abs) {
                max_abs = a;
                piv = r;
            }
        }
        if (max_abs == 0.0) {
            fprintf(stderr, "Singular normal matrix\n");
            free(data);
            return 6;
        }
        if (piv != i) {
            for (int j = i; j < 7; ++j) {
                double tmp = aug[i][j];
                aug[i][j] = aug[piv][j];
                aug[piv][j] = tmp;
            }
        }
        double diag = aug[i][i];
        for (int j = i; j < 7; ++j) {
            aug[i][j] /= diag;
        }
        for (int r = 0; r < 6; ++r) {
            if (r == i) continue;
            double factor = aug[r][i];
            for (int j = i; j < 7; ++j) {
                aug[r][j] -= factor * aug[i][j];
            }
        }
    }

    double beta[6];
    for (int i = 0; i < 6; ++i) {
        beta[i] = aug[i][6];
    }

    double mean_y = sum_y / (double)n_rows;
    double rss = 0.0, rss_c = 0.0;
    double tss = 0.0, tss_c = 0.0;

    for (uint64_t i = 0; i < n_rows; ++i) {
        const double *row = data + i * stride;
        double y = row[6];
        double y_hat = 0.0;
        for (int r = 0; r < 6; ++r) {
            y_hat += row[r] * beta[r];
        }
        double e = y - y_hat;
        double d = y - mean_y;
        kahan_add(&rss, &rss_c, e * e);
        kahan_add(&tss, &tss_c, d * d);
    }

    double r2 = 1.0 - (rss / tss);
    double rmse = sqrt(rss / (double)n_rows);

    printf("N=%llu\n", (unsigned long long)n_rows);
    for (int i = 0; i < 6; ++i) {
        printf("BETA%d=%.15f\n", i, beta[i]);
    }
    printf("R2=%.15f\n", r2);
    printf("RMSE=%.15f\n", rmse);
    printf("RSS=%.15f\n", rss);
    printf("TSS=%.15f\n", tss);

    free(data);
    return 0;
}
