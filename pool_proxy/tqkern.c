/* t2735 (P2b do codec do frio) — kernel nativo (C, double escalar) do TurboQuant.
 *
 * O brief cobra >= 100 MB/s de linhas q8_0; o caminho numpy da t2734 fica em 8,2 MB/s e o
 * caminho numpy otimizado (pool_proxy/tqfast.py) em ~25-55 MB/s, que nao paga 3,3 GiB de
 * slot. Este kernel faz o mesmo trabalho em C com OpenMP.
 *
 * REGRA DE OURO: **os bytes gravados tem de ser os mesmos do caminho puro do Python**
 * (`pool_proxy/turboquant.py`), bit a bit. Para isso:
 *
 *   - toda a aritmetica e' `double` escalar **na mesma ordem do caminho puro** (norma e
 *     produto escalar somados de i = 0..dim-1, sem reordenacao, sem FMA): soma de doubles
 *     sequencial e' IEEE-exata, entao o resultado independe de compilador/plataforma;
 *   - o empacotamento e' o fluxo little-endian continuo de `_pack` (LSB primeiro);
 *   - BF16 e' round-to-nearest-even igual ao `bf16_bits` (double -> float32 -> 16 bits;
 *     inf/nan passam como estao);
 *   - o q8_0 de volta usa a mesma regra do `rows_encode` (d = amax/127 em double, metade
 *     para longe do zero, clamp em +-127, escala em half com RNE **direto do double**).
 *
 * Compilar com `-ffp-contract=off` (sem FMA) e **sem** `-ffast-math`. Paralelismo e' por
 * **linha** (cada linha e' independente), entao o resultado nao muda com o numero de threads.
 *
 * Sem Python.h: a biblioteca e' carregada por `ctypes` (`tqkern_native.py`), o que dispensa
 * headers do interpretador e permite compilar em qualquer host x86_64.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define Q8_0_BLOCK 32
#define Q8_0_BYTES 34

/* ---------- conversoes exatas (mesmas do Python) ---------- */

static uint16_t double_to_bf16(double v) {
    float f = (float) v;                 /* double -> float32: RNE, igual ao `struct '<f'` */
    uint32_t raw;
    memcpy(&raw, &f, sizeof(raw));
    if ((raw & 0x7F800000u) == 0x7F800000u) {
        return (uint16_t) (raw >> 16);   /* inf/nan passam como estao */
    }
    const uint32_t lsb = (raw >> 16) & 1u;
    return (uint16_t) ((raw + 0x7FFFu + lsb) >> 16);
}

static double bf16_to_double(uint16_t bits) {
    const uint32_t raw = ((uint32_t) bits) << 16;
    float f;
    memcpy(&f, &raw, sizeof(f));
    return (double) f;
}

/* IEEE half -> double (exato; mesma semantica do `struct.unpack('<e')` do Python). */
static double half_to_double(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t raw;
    if (exp == 0x1F) {                                  /* inf / nan */
        raw = sign | 0x7F800000u | (mant << 13);
    } else if (exp == 0) {
        if (mant == 0) {
            raw = sign;                                 /* +-0 */
        } else {                                        /* subnormal: normaliza */
            int e = -1;
            do {
                ++e;
                mant <<= 1;
            } while ((mant & 0x400u) == 0);
            mant &= 0x3FFu;
            raw = sign | ((uint32_t) (127 - 15 - e) << 23) | (mant << 13);
        }
    } else {
        raw = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &raw, sizeof(f));
    return (double) f;
}

/* double -> half com round-to-nearest-even **direto** (numpy `astype('<f2')` nao passa por
 * float32; a dupla arredondagem mudaria o byte em casos raros). */
static uint16_t double_to_half(double v) {
    uint64_t raw;
    memcpy(&raw, &v, sizeof(raw));
    const uint16_t sign = (uint16_t) ((raw >> 48) & 0x8000u);
    const uint64_t absraw = raw & 0x7FFFFFFFFFFFFFFFULL;
    if (absraw > 0x7FF0000000000000ULL) {               /* nan */
        return (uint16_t) (sign | 0x7E00u);
    }
    if (absraw == 0x7FF0000000000000ULL) {              /* inf */
        return (uint16_t) (sign | 0x7C00u);
    }
    if (absraw >= 0x40F0000000000000ULL) {              /* >= 65536 -> inf */
        return (uint16_t) (sign | 0x7C00u);
    }
    if (absraw < 0x3F10000000000000ULL) {               /* |v| < 2^-14 -> half subnormal */
        const double scaled = fabs(v) * 16777216.0;     /* 2^24 */
        const double fl = floor(scaled);
        uint32_t base = (uint32_t) fl;
        const double frac = scaled - fl;
        if (frac > 0.5 || (frac == 0.5 && (base & 1u))) {
            base += 1u;
        }
        if (base == 0u) {
            return (uint16_t) sign;
        }
        if (base >= 0x400u) {                           /* virou normal */
            return (uint16_t) (sign | (1u << 10) | (base - 0x400u));
        }
        return (uint16_t) (sign | base);
    }
    const uint32_t exp = (uint32_t) (((absraw >> 52) & 0x7FFu) - 1023u + 15u);
    const uint64_t mant = absraw & 0x000FFFFFFFFFFFFFULL;
    uint32_t out = (exp << 10) | (uint32_t) (mant >> 42);
    const uint64_t rem = mant & ((1ULL << 42) - 1ULL);
    const uint64_t mid = 1ULL << 41;
    if (rem > mid || (rem == mid && (out & 1u))) {
        out += 1u;
    }
    if ((out & 0x7C00u) == 0x7C00u) {                   /* estourou para inf */
        return (uint16_t) (sign | 0x7C00u);
    }
    return (uint16_t) (sign | out);
}

/* ---------- q8_0 ---------- */

static void q8_0_dequant_row(const unsigned char *row, int n_values, double *out) {
    const int nblk = n_values / Q8_0_BLOCK;
    for (int b = 0; b < nblk; ++b) {
        const unsigned char *blk = row + (size_t) b * Q8_0_BYTES;
        uint16_t sh;
        memcpy(&sh, blk, 2);
        const double scale = half_to_double(sh);
        const signed char *qs = (const signed char *) (blk + 2);
        for (int i = 0; i < Q8_0_BLOCK; ++i) {
            out[(size_t) b * Q8_0_BLOCK + i] = (double) qs[i] * scale;
        }
    }
}

static void q8_0_quant_row(const double *values, int n_values, unsigned char *row) {
    const int nblk = n_values / Q8_0_BLOCK;
    for (int b = 0; b < nblk; ++b) {
        const double *blk = values + (size_t) b * Q8_0_BLOCK;
        double amax = 0.0;
        for (int i = 0; i < Q8_0_BLOCK; ++i) {
            const double av = fabs(blk[i]);
            if (av > amax) {
                amax = av;
            }
        }
        const double d = amax / 127.0;
        const double inv = d != 0.0 ? 1.0 / d : 0.0;
        unsigned char *out = row + (size_t) b * Q8_0_BYTES;
        const uint16_t dh = double_to_half(d);
        memcpy(out, &dh, 2);
        signed char *qs = (signed char *) (out + 2);
        for (int i = 0; i < Q8_0_BLOCK; ++i) {
            const double z = blk[i] * inv;
            double q = z >= 0.0 ? floor(z + 0.5) : ceil(z - 0.5);
            if (q > 127.0) {
                q = 127.0;
            } else if (q < -127.0) {
                q = -127.0;
            }
            qs[i] = (signed char) q;
        }
    }
}

/* ---------- nucleo do codec ---------- */

typedef struct {
    int dim;
    int bits;
    int n_thr;
    const double *rot;      /* dim x dim; linha j = `rot[j]` do caminho puro (coluna de Q) */
    const double *thr;
    const double *cent;
} tq_ctx;

static void tq_encode_one(const tq_ctx *c, const double *restrict rot_t,
                          const double *restrict values, unsigned char *restrict out,
                          double *restrict rotated, double *restrict scratch) {
    const int dim = c->dim;
    double acc = 0.0;
    for (int i = 0; i < dim; ++i) {                     /* norma, ordem do caminho puro */
        acc += values[i] * values[i];
    }
    const double norm = sqrt(acc);
    const uint16_t scale_bits = double_to_bf16(norm);
    memcpy(out, &scale_bits, 2);
    const size_t nbytes = (size_t) ((dim * c->bits + 7) / 8);
    unsigned char *packed = out + 2;
    memset(packed, 0, nbytes);
    if (norm == 0.0) {
        return;                                         /* escala 0 + codigos 0 */
    }
    const double inv = sqrt((double) dim) / norm;
    for (int i = 0; i < dim; ++i) {
        scratch[i] = values[i] * inv;                   /* pre-escala, como o caminho puro */
        rotated[i] = 0.0;
    }
    /* rotacionado[j] = sum_i rot[j][i]*scratch[i], acumulado em i crescente.
       AXPY por coordenada: mesma ordem da soma do caminho puro e vetorizavel sobre j. */
    for (int i = 0; i < dim; ++i) {
        const double vi = scratch[i];
        const double *col = rot_t + (size_t) i * dim;    /* col[j] = rot[j][i] */
        for (int j = 0; j < dim; ++j) {
            rotated[j] += col[j] * vi;
        }
    }
    const int mask = (1 << c->bits) - 1;
    int bitpos = 0;
    for (int j = 0; j < dim; ++j) {
        int code = 0;
        while (code < c->n_thr && c->thr[code] <= rotated[j]) {   /* bisect_right */
            ++code;
        }
        const int value = code & mask;
        for (int k = 0; k < c->bits; ++k) {
            if ((value >> k) & 1) {
                const int pos = bitpos + k;
                packed[pos >> 3] |= (unsigned char) (1u << (pos & 7));
            }
        }
        bitpos += c->bits;
    }
}

static void tq_decode_one(const tq_ctx *c, const unsigned char *restrict in,
                          double *restrict out) {
    const int dim = c->dim;
    uint16_t scale_bits;
    memcpy(&scale_bits, in, 2);
    const double norm = bf16_to_double(scale_bits);
    if (norm == 0.0) {
        memset(out, 0, sizeof(double) * (size_t) dim);
        return;
    }
    const unsigned char *packed = in + 2;
    const int mask = (1 << c->bits) - 1;
    for (int i = 0; i < dim; ++i) {
        out[i] = 0.0;
    }
    int bitpos = 0;
    for (int j = 0; j < dim; ++j) {                     /* `unrotate`: rot.T @ cent[c] */
        int code = 0;
        for (int k = 0; k < c->bits; ++k) {
            const int pos = bitpos + k;
            if ((packed[pos >> 3] >> (pos & 7)) & 1) {
                code |= 1 << k;
            }
        }
        bitpos += c->bits;
        const double cj = c->cent[code & mask];
        const double *rj = c->rot + (size_t) j * dim;
        for (int i = 0; i < dim; ++i) {
            out[i] += rj[i] * cj;
        }
    }
    const double factor = norm / sqrt((double) dim);
    for (int i = 0; i < dim; ++i) {
        out[i] *= factor;
    }
}

/* ---------- API publica (ctypes) ---------- */

int tq_kernel_version(void) {
    return 1;
}

/* Encode: `n_rows` linhas q8_0 (row_bytes cada) -> n_rows * n_vec_row vetores codificados. */
int tq_encode_rows(int dim, int bits, const double *rot, const double *thr, int n_thr,
                   const double *cent, long long n_rows, long long row_bytes,
                   const unsigned char *rows, unsigned char *out) {
    tq_ctx ctx;
    ctx.dim = dim;
    ctx.bits = bits;
    ctx.n_thr = n_thr;
    ctx.rot = rot;
    ctx.thr = thr;
    ctx.cent = cent;
    const int n_values = (int) (row_bytes / Q8_0_BYTES) * Q8_0_BLOCK;
    const int n_vec_row = n_values / dim;
    const size_t stride = (size_t) (2 + (dim * bits + 7) / 8);
    int rc = 0;

    /* transposta da rotacao: colunas contiguas para o AXPY por coordenada do encode */
    double *rot_t = (double *) malloc(sizeof(double) * (size_t) dim * (size_t) dim);
    if (rot_t == NULL) {
        return 1;
    }
    for (int j = 0; j < dim; ++j) {
        for (int i = 0; i < dim; ++i) {
            rot_t[(size_t) i * dim + j] = rot[(size_t) j * dim + i];
        }
    }

#pragma omp parallel
    {
        double *values = (double *) malloc(sizeof(double) * (size_t) n_values);
        double *scratch = (double *) malloc(sizeof(double) * (size_t) dim);
        double *rotated = (double *) malloc(sizeof(double) * (size_t) dim);
        if (values == NULL || scratch == NULL || rotated == NULL) {
#pragma omp atomic write
            rc = 1;
        }
#pragma omp for schedule(static)
        for (long long r = 0; r < n_rows; ++r) {
            if (rc) {
                continue;
            }
            const unsigned char *row = rows + (size_t) r * (size_t) row_bytes;
            q8_0_dequant_row(row, n_values, values);
            unsigned char *dst = out + (size_t) r * (size_t) n_vec_row * stride;
            for (int v = 0; v < n_vec_row; ++v) {
                tq_encode_one(&ctx, rot_t, values + (size_t) v * dim,
                              dst + (size_t) v * stride, rotated, scratch);
            }
        }
        free(values);
        free(scratch);
        free(rotated);
    }
    free(rot_t);
    return rc;
}

/* Decode: n_rows linhas de vetores codificados -> n_rows linhas q8_0 requantizadas. */
int tq_decode_rows(int dim, int bits, const double *rot, const double *thr, int n_thr,
                   const double *cent, long long n_rows, long long row_bytes,
                   const unsigned char *in, unsigned char *rows) {
    tq_ctx ctx;
    ctx.dim = dim;
    ctx.bits = bits;
    ctx.n_thr = n_thr;
    ctx.rot = rot;
    ctx.thr = thr;
    ctx.cent = cent;
    const int n_values = (int) (row_bytes / Q8_0_BYTES) * Q8_0_BLOCK;
    const int n_vec_row = n_values / dim;
    const size_t stride = (size_t) (2 + (dim * bits + 7) / 8);
    int rc = 0;

#pragma omp parallel
    {
        double *values = (double *) malloc(sizeof(double) * (size_t) n_values);
        if (values == NULL) {
#pragma omp atomic write
            rc = 1;
        }
#pragma omp for schedule(static)
        for (long long r = 0; r < n_rows; ++r) {
            if (rc) {
                continue;
            }
            const unsigned char *src = in + (size_t) r * (size_t) n_vec_row * stride;
            for (int v = 0; v < n_vec_row; ++v) {
                tq_decode_one(&ctx, src + (size_t) v * stride, values + (size_t) v * dim);
            }
            q8_0_quant_row(values, n_values, rows + (size_t) r * (size_t) row_bytes);
        }
        free(values);
    }
    return rc;
}

/* ---------- conversao BF16 do estado recorrente (F32 -> BF16 e volta) ----------
 *
 * O estado recorrente (GDN) do blob do 35B e' F32 e ocupa 60% do arquivo (72,8 MB por
 * copia, 4 copias). BF16 e' o passo "quase sem perda" do brief: mesma faixa de expoente,
 * 8 bits de mantissa (NMSE ~1e-7 medido nos tensores reais), metade dos bytes.
 * A conversao e' **exata e reversivel** na ida (BF16 -> F32 devolve o valor original
 * arredondado; nao ha' "drift" entre idas e voltas) e usa a MESMA regra do `bf16_bits`
 * do caminho puro: round-to-nearest-even, inf/nan passam como estao.
 */

int tq_f32_to_bf16(const unsigned char *src, long long n_values, unsigned char *dst) {
    if (n_values < 0) {
        return 2;
    }
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n_values; ++i) {
        uint32_t raw;
        memcpy(&raw, src + (size_t) i * 4, 4);
        uint16_t out;
        if ((raw & 0x7F800000u) == 0x7F800000u) {
            out = (uint16_t) (raw >> 16);
        } else {
            const uint32_t lsb = (raw >> 16) & 1u;
            out = (uint16_t) ((raw + 0x7FFFu + lsb) >> 16);
        }
        memcpy(dst + (size_t) i * 2, &out, 2);
    }
    return 0;
}

int tq_bf16_to_f32(const unsigned char *src, long long n_values, unsigned char *dst) {
    if (n_values < 0) {
        return 2;
    }
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n_values; ++i) {
        uint16_t bits;
        memcpy(&bits, src + (size_t) i * 2, 2);
        const uint32_t raw = ((uint32_t) bits) << 16;
        memcpy(dst + (size_t) i * 4, &raw, 4);
    }
    return 0;
}
