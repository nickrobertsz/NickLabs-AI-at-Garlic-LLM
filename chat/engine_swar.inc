// The 9B's SWAR int4 x int8 products (q4s, fmt 6; q3s, fmt 8; shaders/spec.h and shaders/swar8.h): which kernel runs
// for a matrix and a number of tokens, and the dispatches. Included by engine.c after dispatch() and W();
// tests/swar_groups_test.c includes it with stubs for them.
//
// Y[t] (+)= W X[t] for n rows of X (row-major, cols floats each) into Y rows of t->rows: the activations go to int8
// per block of 32 once (quant_x8), then the weights are read once per group of 8 rows while 8 are left (swar_mv8_*:
// when kernels.bin has them and swar_tune chose one for this shape that matches 4 + 4), and once per group of up to 4
// rows for the rest (swar_mv<n>), each with the variant swar_tune chose for this shape and count: the fixed table's
// (swar_base) or the fastest (split-K ones add their parts with sum_split). Every token's sums keep the order of
// spec.h's kernel of the same waves and split, so a token's bits depend on the variant, not on how many tokens share
// the read.
// gate (0 = none): a GPU word; when it is not 0 the kernels do nothing (the draft chain after it stopped).
static const uint32_t swar_waves[5] = {4, 8, 16, 8, 8}, swar_split[5] = {1, 1, 1, 2, 4};

// The 8-token variants (shaders/swar8.h): q4s has the first four, q3s w8, w4_r2 and w4 (NULL in k_swar8 / k_swar38
// where there is none). _r<R>: the waves' sums gathered R tokens at a time; _o5: at least 5 waves a SIMD.
static const char* const swar8_names[SWAR8_NV] = {"w8", "w8_r4", "w4_r2_o5", "w8_s2", "w4_r2", "w4"};
static const uint32_t swar8_waves[SWAR8_NV] = {8, 8, 4, 8, 4, 4}, swar8_split[SWAR8_NV] = {1, 1, 1, 2, 1, 1};

int swar_fixed = -1;   // (tests: >= 0 forces one variant for every shape and token count, so n tokens sum like 1;
                       //  no groups of 8 then)

// The fixed table: the variant for each of the 9B's shapes on a base PS4, for 1..4 tokens (swar_waves' index) and for
// 8 (swar8_names' index; 255: groups of up to 4). Each is the variant with the lowest median time over eight start-ups'
// swar_tune lines on a base PS4 with these kernels; for 8 tokens, the fastest when its median beat two reads of 4.
// Timing at every start-up picked another variant whenever two were within the noise, and a variant changes the last
// bits of the sums, so the same prompt could give other bits after a restart; with the table it gives the same ones.
// swar_tune_shape still runs each of the table's variants once against w4 (4 + 4 tokens with w4 for 8) and times the
// shape as before when one does not match or cannot run there (kernels.bin without it, split-K too tall for yp).
typedef struct {
    uint32_t fmt, rows, cols;
    uint8_t v[4], v8;
} SwarBase;
static const SwarBase swar_base[] = {
    {6, 12416, 4096, {0, 0, 0, 1}, 0},     // DeltaNet in: w4 w4 w4 w8; 8: w8
    {6, 4096, 4096, {1, 1, 4, 1}, 0},      // DeltaNet out, attention out: w8 w8 s4 w8; 8: w8
    {8, 24576, 4096, {1, 0, 0, 0}, 4},     // gate + up (q3s): w8 w4 w4 w4; 8: w4_r2
    {6, 4096, 12288, {1, 4, 4, 3}, 0},     // down: w8 s4 s4 s2; 8: w8
    {6, 10240, 4096, {0, 3, 3, 0}, 2},     // attention q, k, v: w4 s2 s2 w4; 8: w4_r2_o5
    {6, 248192, 4096, {2, 0, 1, 0}, 255},  // lm_head: w16 w4 w8 w4; 8: none
    {6, 32768, 4096, {0, 1, 1, 0}, 255},   // the draft's rows of lm_head: w4 w8 w8 w4 (one token a product)
    {6, 4096, 8192, {1, 2, 1, 4}, 0},      // MTP head fc: w8 w16 w8 s4; 8: w8
    {6, 24576, 4096, {2, 1, 0, 0}, 255},   // MTP head gate + up (q4s): w16 w8 w4 w4; 8: none
};

static const SwarBase* swar_base_find(const Tensor* t) {
    for (size_t i = 0; i < sizeof(swar_base) / sizeof(swar_base[0]); i++)
        if (swar_base[i].fmt == t->fmt && swar_base[i].rows == t->rows && swar_base[i].cols == t->cols)
            return &swar_base[i];
    return NULL;
}

// The fixed table or the timing, from /data/garlic_swar.txt (s, n bytes; NULL: no file): "0" times the variants at
// start-up, "1" takes the table; without either, the table on a base PS4 and the timing in Neo mode (a PS4 Pro: more
// compute units, other winners, and the table was not timed there). 1: the table, 0: timed.
static int swar_base_mode(const char* s, size_t n, int neo_hw) {
    if (s && n && (s[0] == '0' || s[0] == '1')) return s[0] == '1';
    return !neo_hw;
}

// One token count's variant from what swar_tune_shape ran: dt[v] its time (< 0: not run), ok[v] its result matched
// the reference's. want >= 0 (the fixed table): want when it ran and matched, else -1 (time the shape instead).
// want < 0 (timed): the fastest that matched, else dflt.
static int swar_pick(int want, const double* dt, const uint8_t* ok, int nv, int dflt) {
    if (want >= 0) return want < nv && dt[want] >= 0 && ok[want] ? want : -1;
    int p = -1;
    for (int v = 0; v < nv; v++)
        if (dt[v] >= 0 && ok[v] && (p < 0 || dt[v] < dt[p])) p = v;
    return p < 0 ? dflt : p;
}

// The 8-token kernels that kernels.bin has, when on (/data/garlic_lotes.txt = 0: off, the prompt's products 4 tokens
// a read as before). Returns how many it found.
static int swar8_kernels(Engine* e, int on) {
    int n = 0;
    for (int v = 0; v < SWAR8_NV; v++) {
        char nm[32];
        e->k_swar8[v] = e->k_swar38[v] = NULL;
        if (!on) continue;
        snprintf(nm, sizeof(nm), "swar_mv8_%s", swar8_names[v]);
        n += (e->k_swar8[v] = kernel_opt(e, nm)) != NULL;
        snprintf(nm, sizeof(nm), "swar3_mv8_%s", swar8_names[v]);
        n += (e->k_swar38[v] = kernel_opt(e, nm)) != NULL;
    }
    return n;
}

static int swar_variant(Engine* e, const Tensor* t, uint32_t n) {
    if (swar_fixed >= 0) return swar_fixed;
    for (int i = 0; i < e->swar_n; i++)
        if (e->swar_tab[i].rows == t->rows && e->swar_tab[i].cols == t->cols && e->swar_tab[i].fmt == t->fmt)
            return e->swar_tab[i].v[n - 1];
    return t->rows >= 16384 ? 0 : 1;   // (before swar_tune: w4 for tall matrices, else w8)
}

// The 8-token variant of this shape, or -1: none (switched off, an older kernels.bin, a shape swar_tune has not timed,
// or none of its variants matched 4 + 4 or beat it).
static int swar_variant8(Engine* e, const Tensor* t) {
    const GpuKernel* const* k = t->fmt == 8 ? e->k_swar38 : e->k_swar8;
    if (swar_fixed >= 0) return -1;
    for (int i = 0; i < e->swar_n; i++)
        if (e->swar_tab[i].rows == t->rows && e->swar_tab[i].cols == t->cols && e->swar_tab[i].fmt == t->fmt) {
            int v = e->swar_tab[i].v8;
            return v < SWAR8_NV && k[v] ? v : -1;
        }
    return -1;
}

// c tokens from row t0 (c = 1..4 with a variant of spec.h's, or 8 with one of swar8.h's). A split-K variant needs its
// parts in yp: 16 rows of the tallest matrix up to SWAR_SPLIT_ROWS; else the plain 8 waves.
static void swar_chunk(Engine* e, const Tensor* t, uint64_t w, int v, uint32_t c, uint32_t t0, uint64_t Y,
                       uint32_t acc, uint64_t gate) {
    uint32_t nb = t->cols / 32, S = c == 8 ? swar8_split[v] : swar_split[v];
    if (S > 1 && (t->rows > e->yp_rows || S * c > 16)) S = 1, v = c == 8 ? 0 : 1;
    const GpuKernel* k = c == 8 ? (t->fmt == 8 ? e->k_swar38 : e->k_swar8)[v]
                                : (t->fmt == 8 ? e->k_swar3 : e->k_swar)[c - 1][v];
    uint64_t y = Y + (uint64_t)t0 * t->rows * 4;
    dispatch(e, k,
             args(e, "ppppppuuup", w, w + t->scales, e->x8 + (uint64_t)t0 * t->cols * 4, e->dx8 + (uint64_t)t0 * nb * 4,
                  e->init8 + (uint64_t)t0 * nb * 4, S > 1 ? e->yp : y, t->cols, t->rows, acc, gate),
             t->rows / 128 * S, 64 * (c == 8 ? swar8_waves[v] : swar_waves[v]));
    if (S > 1)
        dispatch(e, e->k_sumsplit, args(e, "ppuuup", e->yp, y, c * t->rows, S, acc, gate), (c * t->rows + 255) / 256, 256);
}

// The n rows whose int8 form is in x8 / dx8 / init8: groups of 8 while 8 are left (when the shape has an 8-token
// variant), the rest in groups of up to 4.
static void swar_groups(Engine* e, const Tensor* t, uint64_t w, uint32_t n, uint64_t Y, uint32_t acc, uint64_t gate) {
    uint32_t t0 = 0;
    int v8 = n >= 8 ? swar_variant8(e, t) : -1;
    if (v8 >= 0)
        for (; n - t0 >= 8; t0 += 8) swar_chunk(e, t, w, v8, 8, t0, Y, acc, gate);
    for (; t0 < n; t0 += 4) {
        uint32_t c = n - t0 < 4 ? n - t0 : 4;
        swar_chunk(e, t, w, swar_variant(e, t, c), c, t0, Y, acc, gate);
    }
}

static void swar_mm(Engine* e, uint32_t idx, uint64_t X, uint64_t Y, uint32_t n, uint32_t acc, uint64_t gate) {
    const Tensor* t = &e->t[idx];
    uint32_t nb = t->cols / 32;
    dispatch(e, e->k_qx8, args(e, "ppppup", X, e->x8, e->dx8, e->init8, n * nb, gate), (n * nb + 255) / 256, 256);
    swar_groups(e, t, W(e, idx), n, Y, acc, gate);
}
