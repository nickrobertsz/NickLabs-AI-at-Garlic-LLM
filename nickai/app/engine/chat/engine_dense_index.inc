#ifndef ENGINE_DENSE_INDEX
#define ENGINE_DENSE_INDEX
#include <math.h>
// PMD1 extends the common index header. Fields are little-endian on the console and host.
static int dense_header(Engine* e, const uint8_t* p, size_t size, uint32_t* rec0) {
    uint32_t x[8];
    if (size < 224) return -1;
    memcpy(x, p + 192, sizeof(x));
    e->arch = x[0];
    e->has_head = x[1] & 1;
    e->qk_norm = (x[1] >> 1) & 1;
    e->qkv_bias = (x[1] >> 2) & 1;
    e->dense_stride = (x[1] >> 3) & 1;
    e->kv_int8 = (x[1] >> 4) & 1;
    e->rope_method = x[2];
    e->rope_original = x[3];
    memcpy(&e->rope_factor, x + 4, 4);
    memcpy(&e->rope_low, x + 5, 4);
    memcpy(&e->rope_high, x + 6, 4);
    e->im_start = x[7];
    if (e->arch < ARCH_QWEN2 || e->arch > ARCH_LLAMA || x[1] > 63 || ((x[1] & 48) && !e->dense_stride) ||
        e->qk_norm != (e->arch == ARCH_QWEN3) || !e->max_seq || (!e->dense_stride && e->max_seq != 2048) ||
        (e->head_dim != 64 && e->head_dim != 128 && e->head_dim != 256) ||
        !e->n_kv || !e->n_heads || e->n_heads > 512 || e->n_heads % e->n_kv || e->n_heads / e->n_kv > 8 ||
        !e->hidden || e->hidden > 65536 || e->hidden % 32 || !e->inter || e->inter > 262144 || e->inter % 32 ||
        !e->vocab || e->vocab > (1u << 20) || !e->n_layers || e->n_layers > 128 ||
        !isfinite(e->eps) || e->eps <= 0 || !isfinite(e->rope_theta) || e->rope_theta <= 0 ||
        e->rope_method > 3 || !isfinite(e->rope_factor) || e->rope_factor <= 0 ||
        (e->rope_method == 2 && (!e->rope_original || !isfinite(e->rope_low) || !isfinite(e->rope_high) ||
                                  e->rope_low <= 0 || e->rope_high <= e->rope_low)) ||
        e->n_tensors != 2 + e->n_layers * (8 + e->qkv_bias) + e->has_head) return -1;
    *rec0 = 224;
    if (e->rope_method == 3) { // GGUF stores Llama 3 wavelength factors directly.
        *rec0 += 2 * e->head_dim;
        if (size < *rec0) return -1;
        memcpy(e->rope_divisors, p + 224, 2 * e->head_dim);
        for (unsigned i = 0; i < e->head_dim / 2; i++)
            if (!isfinite(e->rope_divisors[i]) || e->rope_divisors[i] <= 0) return -1;
    }
    if (x[1] & 32) {
        if (size < *rec0 + 4 * e->n_layers) return -1;
        memcpy(e->dense_window, p + *rec0, 4 * e->n_layers);
        *rec0 += 4 * e->n_layers;
    }
    return 0;
}

// Matrices: 9 = int8 blocks of 32 (q8b, 8.5 bits), 3 = q4i (4.5 bits), 5 = q3i (3.5 bits). q4i / q3i are the
// interleaved 64-row-tile layouts of pc/q4.py / pc/q3.py, run by matvec_q4i / matvec_q3i (shaders/common.h).
static int dense_matrix_size(uint32_t fmt, uint32_t rows, uint64_t n, uint64_t* scales, uint64_t* size) {
    if (fmt == 9) { *scales = n; *size = n + n / 16; return 1; }
    if (rows % 64) return 0;
    if (fmt == 3) { *scales = n / 2; *size = n / 2 + n / 16; return 1; }
    if (fmt == 5) { *scales = n / 32 * 12; *size = n / 32 * 12 + n / 16; return 1; }
    return 0;
}

static int dense_tensor(const Engine* e, uint32_t idx, uint32_t rows, uint32_t cols) {
    const Tensor* t = e->t + idx;
    uint64_t n = (uint64_t)rows * cols, scales = 0, size = rows * 4ull;
    if (t->off % 4 || t->off > e->weights_size || t->size > e->weights_size - t->off || t->rows != rows ||
        t->cols != cols)
        return 0;
    if (!t->size && !t->off && !t->scales) return t->fmt == (cols ? 9u : 0u) || (cols && (t->fmt == 3 || t->fmt == 5));
    if (cols ? !dense_matrix_size(t->fmt, rows, n, &scales, &size) : t->fmt != 0) return 0;
    if (idx == 0 && t->fmt == 5) return 0;   // the embedding row gather exists for q8b and q4i only
    return t->scales == scales && t->size == size;
}

static int dense_records(const Engine* e) {
    uint32_t h = e->hidden, m = e->inter, d = e->head_dim, q = e->n_heads * d;
    uint32_t qkv = q + 2 * e->n_kv * d, norm = e->qk_norm ? d : 0;
    if (!dense_tensor(e, 0, e->vocab, h) || !dense_tensor(e, 1, h, 0)) return -1;
    for (uint32_t i = 0; i < e->n_layers; i++) {
        uint32_t b = e->layer_base[i];
        if (!dense_tensor(e,b,h,0) || !dense_tensor(e,b+1,h,0) || !dense_tensor(e,b+2,norm,0) ||
            !dense_tensor(e,b+3,norm,0) || !dense_tensor(e,b+4,qkv,h) || !dense_tensor(e,b+5,h,q) ||
            !dense_tensor(e,b+6,2*m,h) || !dense_tensor(e,b+7,h,m) ||
            (e->qkv_bias && !dense_tensor(e,b+8,qkv,0))) return -1;
    }
    return e->has_head && !dense_tensor(e,e->n_tensors-1,e->vocab,h) ? -1 : 0;
}

#endif
