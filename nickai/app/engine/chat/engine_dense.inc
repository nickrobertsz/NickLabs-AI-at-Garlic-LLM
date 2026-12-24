#include "engine_dense_index.inc"

static double rope_frequency(const Engine* e, uint32_t i) {
    double freq = pow((double)e->rope_theta, -2.0 * i / e->rope_dim);
    if (e->rope_method == 1) return freq / e->rope_factor;
    if (e->rope_method == 3) return freq / e->rope_divisors[i];
    if (e->rope_method == 2) {
        double cycles = e->rope_original * freq / 6.283185307179586;
        double smooth = fmin(1., fmax(0., (cycles - e->rope_low) / (e->rope_high - e->rope_low)));
        return freq * (smooth + (1. - smooth) / e->rope_factor);
    }
    return freq;
}

// Use the mapped arena on this load. A bundle can be moved to a console whose
// reservation is smaller than the converter's arena. All allocations before
// the final tensor start at 256-byte boundaries (gpu_alloc).
static uint64_t dense_aligned(uint64_t n) { return (n + 255) & ~255ull; }

static uint32_t dense_kv_stride(const Engine* e, uint32_t layer, uint32_t ctx) {
    uint32_t w = e->dense_window[layer];
    return w && w < ctx ? w : ctx;
}

static uint32_t dense_part_seq(const Engine* e, uint32_t ctx) {
    uint32_t longest = 0;
    for (uint32_t i = e->l0; i < e->l1; i++) {
        uint32_t stride = dense_kv_stride(e, i, ctx);
        if (stride > longest) longest = stride;
    }
    return longest;
}

static void dense_pf_widths(const Engine* e, uint64_t* a, uint64_t* h) {
    uint64_t q = (uint64_t)e->n_heads * e->head_dim;
    uint64_t qkv = q + 2ull * e->n_kv * e->head_dim;
    *a = qkv > 2ull * e->inter ? qkv : 2ull * e->inter;
    *h = q > e->inter ? q : e->inter;
}

static uint32_t dense_load_context(const Engine* e) {
    uint64_t weights = e->weights_size;
    if (e->stage_weights) {
        weights = 0;
        uint32_t start = e->layer_base[e->l0];
        uint32_t end = e->l1 < e->n_layers ? e->layer_base[e->l1] : e->n_tensors;
        for (uint32_t i = 0; i < e->n_tensors; i++) {
            if ((i >= start && i < end) || (!e->l0 && !i) ||
                (e->l1 == e->n_layers && (i == 1 || i == e->head_idx)))
                weights = dense_aligned(weights) + e->t[i].size;
        }
    }
    uint64_t h = e->hidden, m = e->inter, d = e->head_dim, q = e->n_heads, k = e->n_kv;
    const uint64_t buffers[] = {
        4*h, 4*h, 4*q*d, 4*m, 4*((m > h ? m : h)/32)+4096, 4*STEPS_PER_SUBMIT*h,
        4*(q+2*k)*d, 256, 4*h, 8*m, 4*h, 4ull*e->vocab, 256, 4096*4
    };
    uint64_t fixed = dense_aligned(e->next) + weights;
    for (unsigned i = 0; i < sizeof(buffers)/sizeof(buffers[0]); i++) fixed += dense_aligned(buffers[i]);
    if (e->pf) {
        uint64_t a, ph;
        dense_pf_widths(e, &a, &ph);
        fixed += 2*dense_aligned(e->pf_rows*h*4) + dense_aligned(e->pf_rows*a*4) + dense_aligned(e->pf_rows*ph*4);
    }
    if (fixed >= e->mem_size) return 0;

    uint64_t free_bytes = e->mem_size - fixed;
    uint32_t lo = 0, hi = e->max_seq;
    while (lo < hi) {
        uint64_t n = lo + ((uint64_t)hi - lo + 1)/2;
        uint64_t blocks = ((uint64_t)dense_part_seq(e, (uint32_t)n) + ATT_BLOCK - 1)/ATT_BLOCK;
        uint64_t need = dense_aligned(n*d*4) + dense_aligned(q*blocks*(d+2)*4);
        for (uint32_t i = e->l0; i < e->l1; i++)
            need += 2*dense_aligned(dense_kv_stride(e, i, (uint32_t)n)*k*(e->kv_int8 ? d+4 : 2*d));
        if (need <= free_bytes) lo = (uint32_t)n;
        else hi = (uint32_t)n-1;
    }
    return lo;
}
