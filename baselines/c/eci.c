#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static inline size_t align16(size_t n) {
    return (n + 15U) & ~(size_t)15U;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <maritime_chokepoint_matrix.bin>\n", argv[0]);
        return 1;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "Failed to open %s\n", argv[1]);
        return 2;
    }

    char hdr[24];
    if (read(fd, hdr, 24) != 24 || memcmp(hdr, "C2SECI01", 8) != 0) {
        fprintf(stderr, "Invalid C2SECI01 header\n");
        close(fd);
        return 3;
    }
    uint64_t R = 0;
    uint64_t C = 0;
    memcpy(&R, hdr + 8, sizeof(uint64_t));
    memcpy(&C, hdr + 16, sizeof(uint64_t));
    if (R == 0 || C == 0 || R > (1ULL << 24) || C > (1ULL << 24)) {
        fprintf(stderr, "Invalid C2SECI01 dimensions\n");
        close(fd);
        return 3;
    }

    size_t rc = (size_t)R * (size_t)C;
    size_t rr = (size_t)R * (size_t)R;
    size_t map_len = 24 + rc * sizeof(double);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0 || (uint64_t)st.st_size < (uint64_t)map_len) {
        fprintf(stderr, "Truncated C2SECI01 file\n");
        close(fd);
        return 3;
    }
    void *mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        fprintf(stderr, "mmap failed\n");
        return 4;
    }
    const double *restrict X = (const double *)((const char *)mapped + 24);

    /* Single 16-byte aligned zero-initialized workspace (symmetric with silicon_eci) */
    size_t off_rs = 0;
    size_t off_cs = align16(off_rs + R * sizeof(double));
    size_t off_m = align16(off_cs + C * sizeof(double));
    size_t off_w = align16(off_m + rc * sizeof(double));
    size_t off_kc = align16(off_w + rc * sizeof(double));
    size_t off_kp = align16(off_kc + R * sizeof(double));
    size_t off_kci = align16(off_kp + C * sizeof(double));
    size_t off_kpi = align16(off_kci + R * sizeof(double));
    size_t off_mt = align16(off_kpi + C * sizeof(double));
    size_t off_v = align16(off_mt + rr * sizeof(double));
    size_t off_vn = align16(off_v + R * sizeof(double));
    size_t ws_bytes = align16(off_vn + R * sizeof(double));

    char *ws = (char *)calloc(1, ws_bytes);
    if (!ws) {
        fprintf(stderr, "Out of memory\n");
        munmap(mapped, map_len);
        return 5;
    }

    double *restrict rs = (double *)(ws + off_rs);
    double *restrict cs = (double *)(ws + off_cs);
    double *restrict M = (double *)(ws + off_m);
    double *restrict W = (double *)(ws + off_w);
    double *restrict kc = (double *)(ws + off_kc);
    double *restrict kp = (double *)(ws + off_kp);
    double *restrict kc_inv = (double *)(ws + off_kci);
    double *restrict kp_inv = (double *)(ws + off_kpi);
    double *restrict Mt = (double *)(ws + off_mt);
    double *restrict v = (double *)(ws + off_v);
    double *restrict v_next = (double *)(ws + off_vn);

    double total = 0.0;
    for (uint64_t i = 0; i < R; ++i) {
        const double *restrict xrow = X + i * C;
        double rsum = 0.0;
        for (uint64_t j = 0; j < C; ++j) {
            double val = xrow[j];
            rsum += val;
            cs[j] += val;
        }
        rs[i] = rsum;
        total += rsum;
    }

    /* Division-free Balassa RCA (symmetric with silicon_eci) */
    uint64_t active_rca = 0;
    for (uint64_t i = 0; i < R; ++i) {
        double rsum = rs[i];
        if (rsum <= 0.0) continue;
        const double *restrict xrow = X + i * C;
        double *restrict mrow = M + i * C;
        double kci_acc = 0.0;
        for (uint64_t j = 0; j < C; ++j) {
            double csum = cs[j];
            int active = (csum > 0.0) && (xrow[j] * total >= rsum * csum);
            double bit = active ? 1.0 : 0.0;
            mrow[j] = bit;
            active_rca += (uint64_t)active;
            kci_acc += bit;
            kp[j] += bit;
        }
        kc[i] = kci_acc;
    }

    for (uint64_t i = 0; i < R; ++i) {
        kc_inv[i] = (kc[i] > 0.0) ? (1.0 / kc[i]) : 0.0;
    }
    for (uint64_t j = 0; j < C; ++j) {
        kp_inv[j] = (kp[j] > 0.0) ? (1.0 / kp[j]) : 0.0;
    }

    /* Pre-scale W[i][j] = M[i][j] * kp_inv[j] */
    for (uint64_t i = 0; i < R; ++i) {
        const double *restrict mrow = M + i * C;
        double *restrict wrow = W + i * C;
        for (uint64_t j = 0; j < C; ++j) {
            wrow[j] = mrow[j] * kp_inv[j];
        }
    }

    /* M_tilde[i][k] = kc_inv[i] * dot(W[i], M[k]) */
    for (uint64_t i = 0; i < R; ++i) {
        double inv_k = kc_inv[i];
        const double *restrict wrow = W + i * C;
        double *restrict mtrow = Mt + i * R;
        for (uint64_t k = 0; k < R; ++k) {
            const double *restrict mrow = M + k * C;
            double acc = 0.0;
            for (uint64_t j = 0; j < C; ++j) {
                acc += wrow[j] * mrow[j];
            }
            mtrow[k] = inv_k * acc;
        }
    }

    /* 80 deflated power iterations starting from v[i] = (i+1)/R - mean */
    double mv = 0.0;
    for (uint64_t i = 0; i < R; ++i) {
        v[i] = (double)(i + 1) / (double)R;
        mv += v[i];
    }
    mv /= (double)R;
    double n0 = 0.0;
    for (uint64_t i = 0; i < R; ++i) {
        v[i] -= mv;
        n0 += v[i] * v[i];
    }
    n0 = sqrt(n0);
    if (n0 > 0.0) {
        for (uint64_t i = 0; i < R; ++i) {
            v[i] /= n0;
        }
    }

    for (int iter = 0; iter < 80; ++iter) {
        double mw = 0.0;
        for (uint64_t i = 0; i < R; ++i) {
            const double *restrict mtrow = Mt + i * R;
            double acc = 0.0;
            for (uint64_t k = 0; k < R; ++k) {
                acc += mtrow[k] * v[k];
            }
            v_next[i] = acc;
            mw += acc;
        }
        mw /= (double)R;
        double norm2 = 0.0;
        for (uint64_t i = 0; i < R; ++i) {
            v_next[i] -= mw;
            norm2 += v_next[i] * v_next[i];
        }
        double norm = sqrt(norm2);
        if (norm > 0.0) {
            for (uint64_t i = 0; i < R; ++i) {
                v_next[i] /= norm;
            }
        }
        double *tmp = v;
        v = v_next;
        v_next = tmp;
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

    free(ws);
    munmap(mapped, map_len);
    return 0;
}
