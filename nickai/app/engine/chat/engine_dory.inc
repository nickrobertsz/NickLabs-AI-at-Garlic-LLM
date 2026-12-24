#include "engine_dory_index.inc"

// 4-bit cache (kernels built with DORY_TQ): 16 levels for a coordinate of a random unit vector of 128 times sqrt(128), the
// boundaries between them, 128 sign bits (computed by the test in Campaign 10, as pc/turboquant.py does for 256)
static const uint32_t DY_TQ[36] = {
    0xc02c0b7bu, 0xc002e401u, 0xbfcd4105u, 0xbf9f9d48u, 0xbf6fb677u, 0xbf272c54u, 0xbec59dacu, 0xbe02c9bcu,
    0x3e02c9bcu, 0x3ec59dacu, 0x3f272c54u, 0x3f6fb677u, 0x3f9f9d48u, 0x3fcd4105u, 0x4002e401u, 0x402c0b7bu,
    0xc01777beu, 0xbfe98484u, 0xbfb66f26u, 0xbf8bbc42u, 0xbf4b7165u, 0xbf04fd95u, 0xbe838145u, 0x00000000u,
    0x3e838145u, 0x3f04fd95u, 0x3f4b7165u, 0x3f8bbc42u, 0x3fb66f26u, 0x3fe98484u, 0x401777beu, 0x00000000u,
    0x76452f77u, 0x1d5aee0du, 0xda3d646du, 0x05d4b13du,
};

static int dory_kernels(Engine* e) {
    Dory* d = e->dy;
    const struct { const GpuKernel** k; const char* name; } need[] = {
        {&e->k_embed, "embed_q4i"}, {&e->k_bsum, "block_sums"}, {&e->k_mvi, "matvec_q4i"}, {&e->k_mvi8, "matvec_q4i8"},
        {&e->k_copy, "copy_f32"}, {&e->k_add, "add"} /* the start-up self-test */, {&e->k_rmsnorm, "rmsnorm"}, {&e->k_rmsr, "rmsnorm_rows"}, {&e->k_mm4r, "mm_q4i_rows"},
        {&e->k_convr, "conv_silu_rows"}, {&e->k_qk, "qk_rope_cache"}, {&e->k_attn, "attn_part"},
        {&e->k_attn_comb, "attn_combine"}, {&e->k_sample, "sample"}, {&d->k_gdp, "gdp_rows"},
        {&d->k_gnorm, "gdp_norm_rows"}, {&d->k_relu2, "relu2_rows"}, {&d->k_film, "film_rows"},
        {&d->k_scale, "scale_rows"}, {&d->k_adds, "add_scaled_rows"}, {&d->k_lin, "loop_input_rows"},
        {&d->k_lupd, "loop_update_rows"}};
    if (!kernel(e, "dory2")) return -1;
    for (unsigned i = 0; i < sizeof(need) / sizeof(need[0]); i++)
        if (!(*need[i].k = kernel(e, need[i].name))) return -1;
    for (int i = 0; i < e->nk; i++)
        if (!strcmp(e->k[i].name, "dory2_tq") &&
            (!(e->k_qk_tq = kernel(e, "dory_cache_tq")) || !(e->k_attn_tq = kernel(e, "dory_part_tq")) ||
             !(e->k_comb_tq = kernel(e, "dory_combine_tq")))) return -1;
    e->pf = 1;
    return 0;
}

// Everything but the weights: work buffers for PF_ROWS tokens, the states for DY_MAX_LOOPS, then the attention cache in
// what is left after the weights and `spare` bytes (conversation snapshots of the caller).
static int dory_memory(Engine* e, uint64_t spare) {
    Dory* d = e->dy;
    uint64_t H = e->hidden * 4ull, R = PF_ROWS;
    uint64_t* buf[] = {&e->pf_x, &d->xn, &d->a, &d->h, &d->o, &d->ad, &d->hin, &d->li, &d->lx, &d->ones, &e->xn, &e->logits,
                       &e->bsum, &e->last, &e->history};
    const uint64_t size[] = {R * H, R * H, R * DY_IN * 4, R * e->inter * 4, R * H, R * DY_RANK * 4, R * H, R * H, R * H, H, H,
                             e->vocab * 4ull, e->inter / 8 + 4096, 256, 4096 * 4};
    for (unsigned i = 0; i < sizeof(size) / sizeof(size[0]); i++)
        if (!(*buf[i] = gpu_alloc(e, size[i]))) return -1;
    float* ones = (float*)(uintptr_t)d->ones;
    for (uint32_t i = 0; i < e->hidden; i++) ones[i] = 1.0f;
    d->conv = (uint64_t*)calloc(e->n_layers * DY_MAX_LOOPS, 8), d->st = (uint64_t*)calloc(e->n_layers * DY_MAX_LOOPS, 8);
    e->kc = (uint64_t*)calloc(e->n_layers, 8), e->vc = (uint64_t*)calloc(e->n_layers, 8);
    if (!d->conv || !d->st || !e->kc || !e->vc) return -1;
    uint32_t n_att = 0;
    for (uint32_t i = 0; i < e->n_layers; i++) {
        n_att += dy_kind(d, i) == DY_ATT;
        for (uint32_t k = 0; dy_kind(d, i) == DY_GDP && k < (dy_middle(d, i) ? DY_MAX_LOOPS : 1); k++)
            if (!(d->conv[DY_VISIT(i, k)] = gpu_alloc(e, DY_CONV_BYTES)) || !(d->st[DY_VISIT(i, k)] = gpu_alloc(e, DY_STATE_BYTES)))
                return -1;
    }
    // per position: 6 caches of 8 x (a key + 128 int8 + a scale), and the partial results of 24 heads per 64 positions
    uint64_t used = e->next + e->weights_size + spare + 4096ull * (2 * n_att + 4);
    if (used >= e->mem_size) return -1;
    uint64_t key = e->head_dim * 2;   // bytes of one key: fp16, or int8 and a scale (kernels built with DORY_K8)
    for (int i = 0; i < e->nk; i++)
        if (!strcmp(e->k[i].name, "dory2_k8")) key = e->head_dim + 4;
    uint64_t val = e->head_dim + 4;
    if (e->k_qk_tq) {
        key = val = e->head_dim / 2 + 4;
        if (!(e->tq_tab = gpu_alloc(e, sizeof(DY_TQ)))) return -1;
        memcpy((void*)(uintptr_t)e->tq_tab, DY_TQ, sizeof(DY_TQ));
    }
    uint64_t per_block = 64ull * n_att * e->n_kv * (key + val) + 24ull * (e->head_dim + 2) * 4;
    uint64_t fit = (e->mem_size - used) / per_block * ATT_BLOCK;
    if (fit < e->max_seq) e->max_seq = (uint32_t)fit;
    e->max_seq &= ~(ATT_BLOCK - 1u);
    if (e->max_seq < 1024) return -1;
    for (uint32_t i = 0; i < e->n_layers; i++)
        if (dy_kind(d, i) == DY_ATT &&
            (!(e->kc[i] = gpu_alloc(e, (uint64_t)e->max_seq * e->n_kv * key)) ||
             !(e->vc[i] = gpu_alloc(e, (uint64_t)e->max_seq * e->n_kv * val)))) return -1;
    e->attn_part = gpu_alloc(e, (uint64_t)e->max_seq / ATT_BLOCK * e->n_heads * (e->head_dim + 2) * 4);
    e->model = gpu_alloc(e, e->weights_size);
    e->ctx_limit = e->lend_ctx = e->max_seq;
    return e->attn_part && e->model ? 0 : -1;
}

static void dory_reset(Engine* e) {
    for (uint32_t v = 0; v < e->n_layers * DY_MAX_LOOPS; v++)
        if (e->dy->conv[v]) {
            memset((void*)(uintptr_t)e->dy->conv[v], 0, DY_CONV_BYTES);
            memset((void*)(uintptr_t)e->dy->st[v], 0, DY_STATE_BYTES);
        }
}

// loops 1..4 for the next conversation (the caller resets the engine); 0 asks for the current number.
int engine_loops(Engine* e, int loops) {
    if (!e->dy) return 0;
    if (loops >= 1 && loops <= DY_MAX_LOOPS) e->dy->loops = (uint32_t)loops;
    return (int)e->dy->loops;
}

// Y = W X for n rows
static void dy_mm(Engine* e, uint32_t idx, uint64_t X, uint64_t Y, uint32_t n) {
    if (n == 1) matvec(e, idx, X, Y);
    else mmr(e, idx, X, Y, n, 0);
}
#define DY_EACH(w, n) (((w) * (n) + 255) / 256), 256
static void dy_film(Engine* e, uint64_t x, uint64_t scale, uint64_t shift, uint32_t w, uint32_t n) {
    dispatch(e, e->dy->k_film, args(e, "pppuu", x, scale, shift, w, n), DY_EACH(w, n));
}
static void dy_add(Engine* e, uint64_t x, uint64_t y, uint64_t g, uint32_t n) {
    dispatch(e, e->dy->k_adds, args(e, "pppuu", x, y, g, e->hidden, n), DY_EACH(e->hidden, n));
}

// Layer i, loop k, over n tokens at pos.. in x; combo = its row of the cond table.
static void dory_layer(Engine* e, uint32_t i, uint32_t k, uint32_t combo, uint64_t x, uint32_t n, uint32_t pos) {
    Dory* d = e->dy;
    uint32_t b = e->layer_base[i], H = e->hidden, kind = dy_kind(d, i), v = DY_VISIT(i, k);
    uint64_t gate = d->ones;
    dispatch(e, e->k_rmsr, args(e, "pppuf", x, W(e, b), d->xn, H, (double)e->eps), n, 256);
    if (i >= d->n_in) {
        uint32_t ad = b + (kind == DY_GDP ? 7 : 3);
        uint64_t c = W(e, ad + 2) + (uint64_t)combo * DY_COND * 4;
        gate = c + 2ull * H * 4;
        dy_film(e, d->xn, c, c + H * 4ull, H, n);
        dy_mm(e, ad, d->xn, d->ad, n);
        dispatch(e, d->k_scale, args(e, "ppuu", d->ad, c + 3ull * H * 4, DY_RANK, n), DY_EACH(DY_RANK, n));
        dy_mm(e, ad + 1, d->ad, d->o, n);
        dy_add(e, d->xn, d->o, d->ones, n);
    }
    if (kind == DY_GDP) {
        dy_mm(e, b + 1, d->xn, d->a, n);
        dispatch(e, e->k_convr, args(e, "pppuuu", d->a, W(e, b + 2), d->conv[v], DY_CONV, DY_IN, n), DY_CONV / 256, 256);
        dispatch(e, d->k_gdp, args(e, "pppppuu", d->a, W(e, b + 3), W(e, b + 4), d->st[v], d->h, DY_IN, n), 96, 64);
        dispatch(e, d->k_gnorm, args(e, "ppf", d->h, W(e, b + 5), (double)e->eps), 8 * n, 64);
        dy_mm(e, b + 6, d->h, d->o, n);
    } else if (kind == DY_MLP) {
        dy_mm(e, b + 1, d->xn, d->h, n);
        dispatch(e, d->k_relu2, args(e, "puu", d->h, e->inter, n), DY_EACH(e->inter, n));
        dy_mm(e, b + 2, d->h, d->o, n);
    } else {
        uint32_t ld = 40 * 128;
        double sc = 1.0 / sqrt((double)e->head_dim);
        dy_mm(e, b + 1, d->xn, d->a, n);
        for (uint32_t r = 0; r < n && e->k_qk_tq; r++)
            dispatch(e, e->k_qk_tq, args(e, "ppppuuuu", d->a + r * ld * 4ull, e->kc[i], e->vc[i], e->tq_tab, pos + r, e->n_heads,
                                         e->n_kv, e->max_seq), e->n_heads + 2 * e->n_kv, 64);
        for (uint32_t r = 0; r < n && !e->k_qk_tq; r++)
            dispatch(e, e->k_qk, args(e, "ppppppuuufu", d->a + r * ld * 4ull, d->ones, d->ones, d->ones, e->kc[i], e->vc[i],
                                      pos + r, e->n_heads, e->n_kv, (double)e->eps, e->max_seq), e->n_heads + 2 * e->n_kv, 64);
        for (uint32_t r = 0; r < n; r++) {
            uint32_t blocks = (pos + r) / ATT_BLOCK + 1;
            uint64_t out = d->h + r * (uint64_t)H * 4;
            if (e->k_qk_tq) {
                dispatch(e, e->k_attn_tq, args(e, "pppppuuufu", d->a + r * ld * 4ull, e->kc[i], e->vc[i], e->attn_part, e->tq_tab,
                                               pos + r, e->n_heads, e->n_kv, sc, e->max_seq), attention_groups(e, blocks), 256);
                dispatch(e, e->k_comb_tq, args(e, "pppuu", e->attn_part, out, e->tq_tab, e->n_heads, blocks), e->n_heads, 128);
                continue;
            }
            dispatch(e, e->k_attn, args(e, "pppppuuufu", d->a + r * ld * 4ull, e->kc[i], e->vc[i], e->attn_part, out, pos + r,
                                        e->n_heads, e->n_kv, sc, e->max_seq), attention_groups(e, blocks), 256);
            if (blocks > 1)
                dispatch(e, e->k_attn_comb, args(e, "ppuu", e->attn_part, out, e->n_heads, blocks), e->n_heads, e->head_dim);
        }
        dy_mm(e, b + 2, d->h, d->o, n);
    }
    dy_add(e, x, d->o, gate, n);
}

// n <= PF_ROWS tokens from position pos; with `sample` the token after the last one is drawn.
static void dory_rows(Engine* e, const uint32_t* tokens, uint32_t n, uint32_t pos, int sample, float inv_temp, uint32_t seed) {
    Dory* d = e->dy;
    uint32_t H = e->hidden, K = d->loops, s = d->seam;
    uint64_t emb = W(e, 0), row = H * 4ull, state = e->pf_x;
    for (uint32_t r = 0; r < n; r++)
        dispatch(e, e->k_embed, args(e, "pppupu", emb, emb + e->t[0].scales, e->last, tokens[r], state + r * row, H), 1, 256);
    for (uint32_t i = 0; i < d->n_in; i++) dory_layer(e, i, 0, 0, state, n, pos);
    dispatch(e, e->k_copy, args(e, "ppu", state, d->hin, n * H), DY_EACH(H, n));
    for (uint32_t k = 0; k < K; k++) {
        uint64_t c = W(e, s + 3) + DY_COMBO(k, K) * 4 * row;
        dispatch(e, d->k_lin, args(e, "pppuu", state, d->hin, d->li, H, n), DY_EACH(H, n));
        if (k) {
            dispatch(e, e->k_rmsr, args(e, "pppuf", d->li, W(e, s), d->lx, H, (double)e->eps), n, 256);
            dy_film(e, d->lx, c, c + row, H, n);
            dy_add(e, d->lx, d->hin, c + 2 * row, n);
        } else {
            dispatch(e, e->k_copy, args(e, "ppu", d->li, d->lx, n * H), DY_EACH(H, n));
        }
        for (uint32_t i = d->n_in; i < d->n_in + d->n_rec; i++) dory_layer(e, i, k, DY_COMBO(k, K), d->lx, n, pos);
        dy_mm(e, s + 1, d->li, d->o, n);
        dispatch(e, d->k_lupd, args(e, "pppppuu", state, d->lx, d->o, W(e, s + 2), c + 3 * row, H, n), DY_EACH(H, n));
    }
    for (uint32_t i = d->n_in + d->n_rec; i < e->n_layers; i++) dory_layer(e, i, 0, K - 1, state, n, pos);
    if (sample) {
        dispatch(e, e->k_rmsnorm, args(e, "pppuf", state + (n - 1) * row, W(e, 1), e->xn, H, (double)e->eps), 1, 256);
        matvec(e, e->head_idx, e->xn, e->logits);
        double min_gap = inv_temp > 0.0f ? 2.9957 / inv_temp : 0.0;
        dispatch(e, e->k_sample, args(e, "pufuppuf", e->logits, e->vocab, (double)inv_temp, seed, e->last, e->history, 0, min_gap),
                 1, 256);
    }
}

static int dory_run(Engine* e, const uint32_t* tokens, int n, int pos0, float inv_temp, uint32_t seed, uint32_t* next) {
    double gpu = 0.0;
    for (int i = 0; i < n; i++)
        if (tokens[i] >= e->vocab) return -1;
    for (int i = 0; i < n; i += PF_ROWS) {
        int c = n - i < PF_ROWS ? n - i : PF_ROWS;
        begin(e);
        dory_rows(e, tokens + i, (uint32_t)c, (uint32_t)(pos0 + i), i + c == n, inv_temp, seed);
        if (submit(e)) return -1;
        gpu += e->last_gpu_seconds;
    }
    e->last_gpu_seconds = gpu;
    if (n > 1) e->pf_seconds = gpu;
    *next = e->last_row = *(volatile uint32_t*)(uintptr_t)e->last;
    return 0;
}

// The states of the loops in use, copied to buf (save) or back.
#include "state_host.h"
static uint64_t dory_state_size(const Engine* e) {
    uint64_t n = 0;
    for (uint32_t i = 0; i < e->n_layers; i++)
        if (dy_kind(e->dy, i) == DY_GDP) n += (dy_middle(e->dy, i) ? e->dy->loops : 1) * (DY_CONV_BYTES + DY_STATE_BYTES);
    return n;
}
static void dory_state_host(Engine* e, uint8_t* p, int save) {
    Dory* d = e->dy;
    for (uint32_t i = 0; i < e->n_layers; i++)
        for (uint32_t k = 0; dy_kind(d, i) == DY_GDP && k < (dy_middle(d, i) ? d->loops : 1); k++) {
            state_host_copy((uint8_t*)(uintptr_t)d->conv[DY_VISIT(i, k)], p, DY_CONV_BYTES, save), p += DY_CONV_BYTES;
            state_host_copy((uint8_t*)(uintptr_t)d->st[DY_VISIT(i, k)], p, DY_STATE_BYTES, save), p += DY_STATE_BYTES;
        }
}
static int dory_state_copy(Engine* e, uint64_t p, int save) {
    Dory* d = e->dy;
    begin(e);
    for (uint32_t i = 0; i < e->n_layers; i++)
        for (uint32_t k = 0; dy_kind(d, i) == DY_GDP && k < (dy_middle(d, i) ? d->loops : 1); k++) {
            const uint64_t at[2] = {d->conv[DY_VISIT(i, k)], d->st[DY_VISIT(i, k)]}, size[2] = {DY_CONV_BYTES, DY_STATE_BYTES};
            for (int j = 0; j < 2; j++, p += size[j - 1]) {
                uint32_t c = (uint32_t)(size[j] / 4);
                dispatch(e, e->k_copy, args(e, "ppu", save ? at[j] : p, save ? p : at[j], c), (c + 255) / 256, 256);
            }
        }
    return submit(e);
}
