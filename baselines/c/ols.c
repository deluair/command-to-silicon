#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static inline void kahan_add(double *restrict sum, double *restrict comp, double val) {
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

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "Failed to open %s\n", argv[1]);
        return 2;
    }

    char hdr[24];
    if (read(fd, hdr, 24) != 24 || memcmp(hdr, "C2SOLS01", 8) != 0) {
        fprintf(stderr, "Invalid C2SOLS01 header\n");
        close(fd);
        return 3;
    }
    uint64_t n_rows = 0;
    uint64_t k = 0;
    memcpy(&n_rows, hdr + 8, sizeof(uint64_t));
    memcpy(&k, hdr + 16, sizeof(uint64_t));
    size_t stride = 7;
    if (k != 6 || n_rows == 0 || n_rows > (1ULL << 50)) {
        fprintf(stderr, "Invalid C2SOLS01 dimensions\n");
        close(fd);
        return 3;
    }

    size_t map_len = 24 + (size_t)n_rows * stride * sizeof(double);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0 || (uint64_t)st.st_size < (uint64_t)map_len) {
        fprintf(stderr, "Truncated C2SOLS01 file\n");
        close(fd);
        return 3;
    }
    void *mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        fprintf(stderr, "mmap failed\n");
        return 4;
    }

    const double *restrict data = (const double *)((const char *)mapped + 24);

    /* Symmetric algorithm with silicon_ols: direct IEEE-754 FMA for X'X & X'y, Kahan for sum_y */
    double xtx[6][6] = {{0.0}};
    double xty[6] = {0.0};
    double sum_y = 0.0;
    double sum_y_c = 0.0;

    for (uint64_t i = 0; i < n_rows; ++i) {
        const double *restrict row = data + i * stride;
        double x0 = row[0], x1 = row[1], x2 = row[2];
        double x3 = row[3], x4 = row[4], x5 = row[5];
        double y = row[6];
        kahan_add(&sum_y, &sum_y_c, y);

        xty[0] += x0 * y;
        xty[1] += x1 * y;
        xty[2] += x2 * y;
        xty[3] += x3 * y;
        xty[4] += x4 * y;
        xty[5] += x5 * y;

        xtx[0][0] += x0 * x0; xtx[0][1] += x0 * x1; xtx[0][2] += x0 * x2;
        xtx[0][3] += x0 * x3; xtx[0][4] += x0 * x4; xtx[0][5] += x0 * x5;
        xtx[1][1] += x1 * x1; xtx[1][2] += x1 * x2; xtx[1][3] += x1 * x3;
        xtx[1][4] += x1 * x4; xtx[1][5] += x1 * x5;
        xtx[2][2] += x2 * x2; xtx[2][3] += x2 * x3; xtx[2][4] += x2 * x4;
        xtx[2][5] += x2 * x5;
        xtx[3][3] += x3 * x3; xtx[3][4] += x3 * x4; xtx[3][5] += x3 * x5;
        xtx[4][4] += x4 * x4; xtx[4][5] += x4 * x5;
        xtx[5][5] += x5 * x5;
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
            munmap(mapped, map_len);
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

    double b0 = aug[0][6], b1 = aug[1][6], b2 = aug[2][6];
    double b3 = aug[3][6], b4 = aug[4][6], b5 = aug[5][6];

    double mean_y = sum_y / (double)n_rows;
    double rss = 0.0, rss_c = 0.0;
    double tss = 0.0, tss_c = 0.0;

    for (uint64_t i = 0; i < n_rows; ++i) {
        const double *restrict row = data + i * stride;
        double y = row[6];
        double y_hat = row[0] * b0 + row[1] * b1 + row[2] * b2
                     + row[3] * b3 + row[4] * b4 + row[5] * b5;
        double e = y - y_hat;
        double d = y - mean_y;
        kahan_add(&rss, &rss_c, e * e);
        kahan_add(&tss, &tss_c, d * d);
    }

    double r2 = 1.0 - (rss / tss);
    double rmse = sqrt(rss / (double)n_rows);

    printf("N=%llu\n", (unsigned long long)n_rows);
    printf("BETA0=%.15f\n", b0);
    printf("BETA1=%.15f\n", b1);
    printf("BETA2=%.15f\n", b2);
    printf("BETA3=%.15f\n", b3);
    printf("BETA4=%.15f\n", b4);
    printf("BETA5=%.15f\n", b5);
    printf("R2=%.15f\n", r2);
    printf("RMSE=%.15f\n", rmse);
    printf("RSS=%.15f\n", rss);
    printf("TSS=%.15f\n", tss);

    munmap(mapped, map_len);
    return 0;
}
