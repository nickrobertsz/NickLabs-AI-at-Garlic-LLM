// Log-probabilities from a row of logits, for the API's logprobs (engine.c engine_logprobs; tests/api_run_test.c).
// The model's own distribution: log softmax at temperature 1 over the whole row, with no min-p and no other filter, so
// the number does not depend on the request's temperature or seed. One pass over the row, a piece at a time (the
// engine reads it out of GPU memory in pieces): the largest logit so far, the sum of exp(x - largest) (rescaled when
// the largest moves), the drawn row's logit, and the rows of the k largest logits in order (ties: the lower row first,
// as sample() picks). exp is a polynomial for 2^f (relative error under 1e-7), cheap enough for 248K values a token.
#ifndef CHAT_LOGPROB_H
#define CHAT_LOGPROB_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef __SSE4_1__
#include <smmintrin.h>
#endif

#define LP_TOP_MAX 20   // alternatives at most (the API's top_logprobs)

// n floats out of GPU memory, which the CPU reads uncached (write-combined): with SSE4.1, streaming loads of 16 bytes,
// which take a whole line at once into a buffer instead of going to memory for every read
static inline void lp_copy(float* dst, const float* src, uint32_t n) {
#ifdef __SSE4_1__
    uint32_t i = 0;
    for (; i < n && ((uintptr_t)(src + i) & 15); i++) dst[i] = src[i];
    for (; i + 16 <= n; i += 16) {   // (a line of 64 bytes)
        __m128i a = _mm_stream_load_si128((__m128i*)(uintptr_t)(src + i));
        __m128i b = _mm_stream_load_si128((__m128i*)(uintptr_t)(src + i + 4));
        __m128i c = _mm_stream_load_si128((__m128i*)(uintptr_t)(src + i + 8));
        __m128i d = _mm_stream_load_si128((__m128i*)(uintptr_t)(src + i + 12));
        _mm_storeu_si128((__m128i*)(dst + i), a);
        _mm_storeu_si128((__m128i*)(dst + i + 4), b);
        _mm_storeu_si128((__m128i*)(dst + i + 8), c);
        _mm_storeu_si128((__m128i*)(dst + i + 12), d);
    }
    for (; i < n; i++) dst[i] = src[i];
#else
    memcpy(dst, src, (size_t)n * 4);
#endif
}

typedef struct {
    float m;             // the largest logit so far
    double s;            // the sum of exp(x - m) so far
    uint32_t want;       // the row drawn
    float want_x;        // its logit, once seen
    int have_want;
    int nan;             // a logit that is not a number was seen
    int k, n;            // alternatives wanted, kept so far
    uint32_t top_row[LP_TOP_MAX];
    float top_x[LP_TOP_MAX];
} LpAcc;

// e^x for x <= 0 (below -87 it is taken as -87: about 1.6e-38, nothing next to the largest term, 1)
static inline float lp_exp(float x) {
    x = x >= -87.0f ? x : -87.0f;   // (not a number: -87 too)
    float t = x * 1.44269504088896341f;   // log2(e)
    int32_t it = (int32_t)t;              // (towards 0: t <= 0, so one more than the floor when t has a fraction)
    float fl = (float)(it - (t < (float)it)), f = t - fl;
    float p = 2.1613808251001458e-4f;      // 2^f on [0, 1): least squares on Chebyshev nodes, 1 + c1 f + ... + c6 f^6
    p = p * f + 1.2467376377979149e-3f;
    p = p * f + 9.675532627376764e-3f;
    p = p * f + 5.5485220156283065e-2f;
    p = p * f + 2.4022932514641399e-1f;
    p = p * f + 6.931470422926238e-1f;
    p = p * f + 1.0f;
    union {
        uint32_t u;
        float f;
    } b = {(uint32_t)((int32_t)fl + 127) << 23};   // 2^fl (fl >= -126 here)
    return p * b.f;
}

static inline void lp_begin(LpAcc* a, uint32_t want, int k) {
    a->m = -3.0e38f;
    a->s = 0.0;
    a->want = want;
    a->want_x = 0.0f;
    a->have_want = 0;
    a->nan = 0;
    a->k = k < 0 ? 0 : k > LP_TOP_MAX ? LP_TOP_MAX : k;
    a->n = 0;
}

// n logits of rows row0 .. row0 + n - 1
static inline void lp_piece(LpAcc* a, const float* x, uint32_t n, uint32_t row0) {
    if (!n || a->nan) return;
    float pm = -3.0e38f;
    int nan = 0;
    for (uint32_t i = 0; i < n; i++) pm = x[i] > pm ? x[i] : pm, nan |= x[i] != x[i];
    if (nan) {   // (the whole row then has none: lp_end says -1)
        a->nan = 1;
        return;
    }
    if (pm > a->m) {
        a->s *= exp((double)a->m - (double)pm);   // (0 the first time: s is 0)
        a->m = pm;
    }
    float m = a->m;
    // e^(x - m) of 256 logits at a time (a loop the compiler makes vector code of), then their sum in double, in four
    // sums (one add does not wait for the one before)
    float e[256];
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (uint32_t i0 = 0; i0 < n; i0 += 256) {
        uint32_t c = n - i0 < 256 ? n - i0 : 256, i = 0;
        for (uint32_t j = 0; j < c; j++) e[j] = lp_exp(x[i0 + j] - m);
        for (; i + 4 <= c; i += 4) s0 += (double)e[i], s1 += (double)e[i + 1], s2 += (double)e[i + 2], s3 += (double)e[i + 3];
        for (; i < c; i++) s0 += (double)e[i];
    }
    a->s += (s0 + s1) + (s2 + s3);
    if (a->want >= row0 && a->want - row0 < n) a->want_x = x[a->want - row0], a->have_want = 1;
    int k = a->k;
    if (!k) return;
    for (uint32_t i = 0; i < n; i++) {
        float v = x[i];
        if (a->n == k && !(v > a->top_x[k - 1])) continue;   // (the common case: not among the k largest)
        int j = a->n < k ? a->n++ : k - 1;   // (full: the last one goes)
        while (j > 0 && a->top_x[j - 1] < v) {   // (an equal one stays before: it has the lower row)
            a->top_x[j] = a->top_x[j - 1], a->top_row[j] = a->top_row[j - 1];
            j--;
        }
        a->top_x[j] = v, a->top_row[j] = row0 + i;
    }
}

// b's pieces taken into a (the same row, its parts done apart; begun with the same want and k): the largest logit, the
// sum rescaled to it, the drawn row's logit, and the k largest of both lists in the same order (a larger logit first;
// equal ones, the lower row first) as one pass over the whole row gives. The rows and their order are one pass's; the
// numbers may differ from one pass's in the last bit (the sum is added up in another order).
static inline void lp_merge(LpAcc* a, const LpAcc* b) {
    a->nan |= b->nan;
    if (b->m > a->m) {
        a->s = a->s * exp((double)a->m - (double)b->m) + b->s;   // (0 + b->s when a saw nothing: its s is 0)
        a->m = b->m;
    } else {
        a->s += b->s * exp((double)b->m - (double)a->m);
    }
    if (b->have_want) a->want_x = b->want_x, a->have_want = 1;
    int k = a->k, i = 0, j = 0, n = 0;
    uint32_t row[LP_TOP_MAX];
    float x[LP_TOP_MAX];
    while (n < k && (i < a->n || j < b->n)) {
        int take_a = j >= b->n || (i < a->n && (a->top_x[i] > b->top_x[j] ||
                                               (a->top_x[i] == b->top_x[j] && a->top_row[i] < b->top_row[j])));
        if (take_a) row[n] = a->top_row[i], x[n++] = a->top_x[i++];
        else row[n] = b->top_row[j], x[n++] = b->top_x[j++];
    }
    memcpy(a->top_row, row, (size_t)n * sizeof(uint32_t));
    memcpy(a->top_x, x, (size_t)n * sizeof(float));
    a->n = n;
}

// The engine's way through a row: always LP_BLOCKS fixed blocks, each in its own LpAcc, put together in block order by
// lp_merge, however many threads do them and in whatever order. So 1 to LP_BLOCKS threads give the same bytes.
#define LP_BLOCKS 4

// Where block b of a row of n logits begins (b = LP_BLOCKS: n): whole 64-byte lines
static inline uint32_t lp_cut(uint32_t n, int b) {
    return b <= 0 ? 0 : b >= LP_BLOCKS ? n : (uint32_t)((uint64_t)n * (uint32_t)b / LP_BLOCKS) & ~15u;
}

// Block b of the row into a (begun by the caller). piece: NULL, or room for 4096 floats into which each piece of the
// row is copied first (lp_copy: a row in memory the CPU reads uncached)
static inline void lp_block(LpAcc* a, const float* row, uint32_t n, int b, float* piece) {
    uint32_t r1 = lp_cut(n, b + 1);
    for (uint32_t i = lp_cut(n, b); i < r1; i += 4096) {
        uint32_t c = r1 - i < 4096 ? r1 - i : 4096;
        if (piece) {
            lp_copy(piece, row + i, c);
            lp_piece(a, piece, c, i);
        } else {
            lp_piece(a, row + i, c, i);
        }
    }
}

// The engine's test file (/data/garlic_lp.txt), its sz bytes as read (no 0 at the end): "<threads> <copy>", threads
// 1 to LP_BLOCKS, copy 0 or not (left out: 1). Without a number first, threads and copy keep their values.
static inline void lp_conf_parse(const char* f, size_t sz, int* threads, int* copy) {
    char s[32];
    size_t k = f ? (sz < sizeof(s) - 1 ? sz : sizeof(s) - 1) : 0;
    if (k) memcpy(s, f, k);
    s[k] = 0;
    int t = 0, c = 1;
    if (sscanf(s, "%d %d", &t, &c) >= 1) {
        *threads = t < 1 ? 1 : t > LP_BLOCKS ? LP_BLOCKS : t;
        *copy = c != 0;
    }
}

// The drawn row's log-probability, and the alternatives' rows and log-probabilities (most likely first). Returns how
// many alternatives, or -1 if the drawn row was not in the pieces or the logits are not numbers.
static inline int lp_end(const LpAcc* a, float* logprob, uint32_t* rows, float* lps) {
    double lz = (double)a->m + log(a->s);   // log of the softmax's denominator
    if (a->nan || !a->have_want || !(a->s >= 1.0) || lz != lz || lz > 1e30 || lz < -1e30) return -1;
    double lp = (double)a->want_x - lz;
    *logprob = (float)(lp < 0.0 ? lp : 0.0);
    for (int i = 0; i < a->n; i++) {
        double v = (double)a->top_x[i] - lz;
        rows[i] = a->top_row[i];
        lps[i] = (float)(v < 0.0 ? v : 0.0);
    }
    return a->n;
}

#endif
