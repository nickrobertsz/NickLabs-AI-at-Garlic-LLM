#ifndef ENGINE_DORY_INDEX
#define ENGINE_DORY_INDEX
// Dory 2.0 (model.idx "PMDY", pc/convert_dory.py; kernels: shaders/dory.cl). Input block, a middle block that runs
// K times (1..4, changeable between conversations) and an output block. A layer that runs K times has K delta-rule and
// convolution states; its attention cache is one per layer, overwritten by each loop (last-loop caching: what the model
// was tested with besides one cache per loop), so the attention memory does not depend on K.
//
// Tensors: 0 embedding, 1 final norm; per layer: norm, then
//   GDP  in [v|k|q|z|b|a], conv, -exp(A_log), dt, gnorm, out      attention  q|k|v, o      MLP  up, down
// and for the middle and output blocks: adapter down, adapter up, cond; then entry norm, state proj, its bias, seam;
// last the output head. cond and seam hold every (loop, K) already evaluated: scale, shift, gate, adapter gate /
// entry scale, entry shift, input mix, update rate.
enum { DY_GDP, DY_ATT, DY_MLP };
#define DY_MAX_LOOPS 4
#define DY_VISIT(l, k) ((l) * DY_MAX_LOOPS + (k))
#define DY_COMBO(k, K) ((K) * ((K) - 1) / 2 + (k))
#define DY_CONV 11264u
#define DY_CONV_BYTES (DY_CONV * 12ull)
#define DY_STATE_BYTES (96ull * 64 * 32 * 4)
#define DY_IN 14720u
#define DY_RANK 256u
#define DY_COND (3 * 3072u + DY_RANK)

typedef struct Dory {
    uint32_t n_in, n_rec, n_out, loops, kinds[4], seam;
    uint64_t *conv, *st;           // [DY_VISIT(layer, loop)]
    uint64_t xn, a, h, o, ad, hin, li, lx, ones;
    const GpuKernel *k_gdp, *k_gnorm, *k_relu2, *k_film, *k_scale, *k_adds, *k_lin, *k_lupd;
} Dory;

static uint32_t dy_kind(const Dory* d, uint32_t i) { return d->kinds[i / 16] >> (i % 16 * 2) & 3; }
static int dy_middle(const Dory* d, uint32_t i) { return i >= d->n_in && i < d->n_in + d->n_rec; }

static int dory_shape(const Engine* e, uint32_t i, uint32_t fmt, uint32_t rows, uint32_t cols) {
    const Tensor* t = &e->t[i];
    uint64_t n = (uint64_t)rows * cols, size = fmt == 3 ? n / 2 + n / 16 : n * 4;
    return i < e->n_tensors && t->fmt == fmt && t->rows == rows && t->cols == cols && t->size == size &&
           t->off % 256 == 0 && t->off <= e->weights_size && size <= e->weights_size - t->off &&
           t->scales == (fmt == 3 ? n / 2 : 0);
}

// Header extension at 192: n_in, n_rec, n_out, loops, kinds[4] (2 bits per layer). Checks every record.
static int dory_index(Engine* e, const uint8_t* p, size_t size) {
    if (size < 224 || size != 224 + 36ull * e->n_tensors || !e->n_layers || e->n_layers > 64 || e->n_tensors > 1024 || e->hidden != 3072 ||
        e->inter != 12288 || e->n_heads != 24 || e->n_kv != 8 || e->head_dim != 128 || e->vocab != 131072) return -1;
    Dory* d = (Dory*)calloc(1, sizeof(Dory));
    e->t = (Tensor*)calloc(e->n_tensors, sizeof(Tensor));
    e->layer_base = (uint32_t*)calloc(e->n_layers, sizeof(uint32_t));
    e->dy = d;
    if (!d || !e->t || !e->layer_base) return -1;
    memcpy(&d->n_in, p + 192, 32);
    if (d->n_in > 64 || d->n_rec > 64 || d->n_out > 64 || d->n_in + d->n_rec + d->n_out != e->n_layers || !d->loops ||
        d->loops > DY_MAX_LOOPS) return -1;
    for (uint32_t i = 0; i < e->n_tensors; i++) {
        const uint8_t* r = p + 224 + i * 36;
        memcpy(&e->t[i].off, r, 8), memcpy(&e->t[i].size, r + 8, 8), memcpy(&e->t[i].rows, r + 16, 4);
        memcpy(&e->t[i].cols, r + 20, 4), memcpy(&e->t[i].scales, r + 24, 8), memcpy(&e->t[i].fmt, r + 32, 4);
    }
    uint32_t H = e->hidden, b = 2;
#define DY_T(f, r, c) if (!dory_shape(e, b++, f, r, c)) return -1
    if (!dory_shape(e, 0, 3, e->vocab, H) || !dory_shape(e, 1, 0, 1, H)) return -1;
    for (uint32_t i = 0; i < e->n_layers; i++) {
        e->layer_base[i] = b;
        DY_T(0, 1, H);
        switch (dy_kind(d, i)) {
        case DY_GDP: DY_T(3, DY_IN, H); DY_T(0, DY_CONV, 4); DY_T(0, 1, 96); DY_T(0, 1, 96); DY_T(0, 1, H); DY_T(3, H, H); break;
        case DY_ATT: DY_T(3, 40 * 128, H); DY_T(3, H, H); break;
        case DY_MLP: DY_T(3, e->inter, H); DY_T(3, H, e->inter); break;
        default: return -1;
        }
        if (i >= d->n_in) { DY_T(3, DY_RANK, H); DY_T(3, H, DY_RANK); DY_T(0, dy_middle(d, i) ? 10 : 4, DY_COND); }
    }
    d->seam = b;
    DY_T(0, 1, H); DY_T(3, H, H); DY_T(0, 1, H); DY_T(0, 10, 4 * H);
    e->head_idx = b;
    DY_T(3, e->vocab, H);
#undef DY_T
    e->has_head = 1, e->im_start = 10, e->im_end = e->eos, e->l1 = e->n_layers;
    return b == e->n_tensors ? 0 : -1;
}

#endif
