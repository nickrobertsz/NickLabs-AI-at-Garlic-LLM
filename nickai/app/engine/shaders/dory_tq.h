// ---- Dory's attention cache in 4 bits (TurboQuant, as attn_tq.h, for heads of 128 without norm and positions) ----
// Include after attn.h. A head x is stored rotated, x' = H (s * x) / sqrt(128), as 4-bit indices of 16 levels and one scale
// |x| / sqrt(128). tq: [0, 16) levels, [16, 31) boundaries, [32, 36) sign bits. The cache has `stride` positions:
//   k  uint [n_kv][16][stride], word w = dims 8w .. 8w + 7; then float scales [n_kv][stride]
//   v  ushort [stride][n_kv][32], word u = dims 4u .. 4u + 3; then float scales [stride][n_kv]
#define TQ_D 128
#define TQ_WORDS (TQ_D / 8)
#define TQ_SQ 11.3137085f
#define TQ_ISQ 0.0883883476f
#define TQ_KSC(kc, n_kv) ((global float*)((global uint*)(kc) + (ulong)(n_kv) * TQ_WORDS * stride))
#define TQ_VSC(vc, n_kv) ((global float*)((global uchar*)(vc) + (ulong)stride * (n_kv) * (TQ_D / 2)))

static void tq_rotate64(local float* hv, float* x, uint j, global const uint* restrict sign) {
    for (uint m = 0; m < 2; m++)
        if (sign[(j >> 5) + 2 * m] >> (j & 31) & 1) x[m] = -x[m];
    float a0 = x[0] + x[1], a1 = x[0] - x[1];
    x[0] = a0, x[1] = a1;
    for (uint h = 1; h < 64; h <<= 1) {
        for (uint m = 0; m < 2; m++) hv[j + 64 * m] = x[m];
        BARRIER();
        for (uint m = 0; m < 2; m++) {
            float o = hv[(j ^ h) + 64 * m];
            x[m] = (j & h) ? o - x[m] : x[m] + o;
        }
        BARRIER();
    }
}

static uint tq_code(float t, global const float* restrict bnd) {
    uint c = 0;
    for (uint k = 0; k < 15; k++) c += t > bnd[k] ? 1u : 0u;
    return c;
}

kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void dory_cache_tq(global float* qkv, global uint* kcache, global uchar* vcache, global const float* restrict tq, uint pos, uint n_heads, uint n_kv, uint stride) {
    local float red[64];
    local float hv[TQ_D];
    local uint cd[TQ_D];
    global const uint* restrict sign = (global const uint*)tq + 32;
    uint g = GID, j = LID;
    global float* h = qkv + g * TQ_D;
    float ss = 0.0f;
    float x[2];
    int is_v = g >= n_heads + n_kv;
    for (uint m = 0; m < 2; m++) {
        x[m] = h[j + 64 * m];
        ss += x[m] * x[m];
    }
    tq_rotate64(hv, x, j, sign);
    for (uint m = 0; m < 2; m++) x[m] *= TQ_ISQ;
    if (g < n_heads) {
        for (uint m = 0; m < 2; m++) h[j + 64 * m] = x[m];
        return;
    }
    // |x'| over the group, then the indices
    ss = x[0] * x[0] + x[1] * x[1];
    red[j] = ss;
    BARRIER();
    for (uint s = 32; s > 0; s >>= 1) {
        if (j < s) red[j] += red[j + s];
        BARRIER();
    }
    float norm = __builtin_sqrtf(red[0]);
    float inv = norm > 0.0f ? (float)TQ_SQ / norm : 0.0f;
    for (uint m = 0; m < 2; m++) cd[j + 64 * m] = tq_code(x[m] * inv, tq + 16);
    BARRIER();
    if (!is_v) {
        uint kv = g - n_heads;
        if (j < TQ_WORDS) {
            uint wd = 0;
            for (uint k = 0; k < 8; k++) wd |= cd[8 * j + k] << (4 * k);
            kcache[((ulong)kv * TQ_WORDS + j) * stride + pos] = wd;
        }
        if (j == 0) TQ_KSC(kcache, n_kv)[(ulong)kv * stride + pos] = norm * TQ_ISQ;
    } else {
        uint kv = g - n_heads - n_kv;
        if (j >= TQ_D / 4) return;   // 32 words per head, 64 threads
        uint u = cd[4 * j] | cd[4 * j + 1] << 4 | cd[4 * j + 2] << 8 | cd[4 * j + 3] << 12;
        ((global ushort*)vcache)[((ulong)pos * n_kv + kv) * 32 + j] = (ushort)u;
        if (j == 0) TQ_VSC(vcache, n_kv)[(ulong)pos * n_kv + kv] = norm * TQ_ISQ;
    }
}

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void dory_part_tq(global const float* q, global const uint* kcache, global const uchar* vcache, global float* part, global const float* restrict tq, uint pos, uint n_heads, uint n_kv, float scale, uint stride)
{
    local float qd[GQ_MAX][TQ_D];
    local float ps[4][GQ_MAX][ATT_BLOCK];
    local float w[GQ_MAX][ATT_BLOCK];
    local float red[GQ_MAX][ATT_BLOCK];
    local float acc[4][GQ_MAX][TQ_D];
    local float cb[16];
    uint t = LID, wv = t >> 6, lane = t & 63;
    uint kv = GID % n_kv, blk = GID / n_kv, gq = n_heads / n_kv, n = pos + 1;
    uint head0 = kv * gq;
    uint p0 = blk * ATT_BLOCK, cnt = n - p0 < ATT_BLOCK ? n - p0 : ATT_BLOCK;
    uint NB = pos / ATT_BLOCK + 1;

    if (t < 16) cb[t] = tq[t];
    for (uint i = t; i < GQ_MAX * TQ_D; i += 256)
        qd[i / TQ_D][i % TQ_D] = i / TQ_D < gq ? q[head0 * TQ_D + i] * scale : 0.0f;
    BARRIER();

    float a[GQ_MAX] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (lane < cnt) {
        uint wd[4];
#pragma unroll
        for (uint i = 0; i < 4; i++) {
            uint w = wv * 4 + i;
            wd[i] = kcache[((ulong)kv * 16 + w) * stride + (p0 + lane)];
        }
        float ks = TQ_KSC(kcache, n_kv)[(ulong)kv * stride + (p0 + lane)];
#pragma unroll
        for (uint i = 0; i < 4; i++)
#pragma unroll
            for (uint e = 0; e < 8; e++) {
                float kf = cb[(wd[i] >> (4 * e)) & 15];
                uint d = wv * 32 + 8 * i + e;
                for (uint h = 0; h < GQ_MAX; h++) a[h] += qd[h][d] * kf;
            }
        for (uint h = 0; h < GQ_MAX; h++) a[h] *= ks;
    }
    for (uint h = 0; h < GQ_MAX; h++) ps[wv][h][lane] = a[h];
    BARRIER();

    float sc = lane < cnt ? ps[0][wv][lane] + ps[1][wv][lane] + ps[2][wv][lane] + ps[3][wv][lane] : -3.0e38f;
    red[wv][lane] = sc;
    BARRIER();
    for (uint st = 32; st > 0; st >>= 1) {
        if (lane < st) red[wv][lane] = __builtin_fmaxf(red[wv][lane], red[wv][lane + st]);
        BARRIER();
    }
    float m = red[wv][0];
    BARRIER();
    float e = lane < cnt ? exp_(sc - m) : 0.0f;
    w[wv][lane] = e;
    red[wv][lane] = e;
    BARRIER();
    for (uint st = 32; st > 0; st >>= 1) {
        if (lane < st) red[wv][lane] += red[wv][lane + st];
        BARRIER();
    }
    float sum = red[wv][0];

    // weighted sum of the values (no branch: past the end the weight is 0 and the position the last one written)
    float o[GQ_MAX][2];
    for (uint h = 0; h < GQ_MAX; h++)
        for (uint d = 0; d < 2; d++) o[h][d] = 0.0f;
    global const ushort* v = (global const ushort*)vcache + ((ulong)p0 * n_kv + kv) * (TQ_D / 4) + lane / 2;
    global const float* vsc = TQ_VSC(vcache, n_kv) + (ulong)p0 * n_kv + kv;
#pragma unroll
    for (uint j = 0; j < ATT_BLOCK / 4; j++) {
        uint jj = wv + 4 * j, jc = jj < cnt ? jj : cnt - 1;
        uint u = v[(ulong)jc * n_kv * (TQ_D / 4)];
        float s = vsc[(ulong)jc * n_kv];
        float vf[2];
        for (uint d = 0; d < 2; d++) vf[d] = cb[(u >> (4 * (d + 2 * (lane & 1)))) & 15];
        for (uint h = 0; h < GQ_MAX; h++) {
            float ww = w[h][jj] * s;
            for (uint d = 0; d < 2; d++) o[h][d] += ww * vf[d];
        }
    }
    for (uint h = 0; h < GQ_MAX; h++)
        for (uint d = 0; d < 2; d++) acc[wv][h][2 * lane + d] = o[h][d];
    BARRIER();
    for (uint i = t; i < gq * TQ_D; i += 256) {
        uint h = i / TQ_D, d = i % TQ_D, qh = head0 + h;
        part[((ulong)qh * NB + blk) * TQ_D + d] = acc[0][h][d] + acc[1][h][d] + acc[2][h][d] + acc[3][h][d];
    }
    if (lane == 0 && wv < gq) {
        uint qh = head0 + wv;
        global float* pm = part + (ulong)n_heads * NB * TQ_D;
        pm[qh * NB + blk] = m;
        pm[(n_heads + qh) * NB + blk] = sum;
    }
}

kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void dory_combine_tq(global const float* part, global float* out, global const float* restrict tq, uint n_heads,
                     uint n_blocks) {
    local float hv[TQ_D];
    global const uint* restrict sign = (global const uint*)tq + 32;
    uint h = GID, t = LID;
    global const float* pm = part + (ulong)n_heads * n_blocks * TQ_D + h * n_blocks;
    global const float* psum = pm + n_heads * n_blocks;
    float m = -3.0e38f;
    for (uint b = 0; b < n_blocks; b++) m = __builtin_fmaxf(m, pm[b]);
    float o = 0.0f, sum = 0.0f;
    for (uint b = 0; b < n_blocks; b++) {
        float wb = exp_(pm[b] - m);
        o += wb * part[((ulong)h * n_blocks + b) * TQ_D + t];
        sum += wb * psum[b];
    }
    hv[t] = o / sum;
    BARRIER();
    for (uint st = 1; st < TQ_D; st <<= 1) {
        if (t < TQ_D / 2) {
            uint i = (t / st) * 2 * st + t % st;
            float a = hv[i], b = hv[i + st];
            hv[i] = a + b;
            hv[i + st] = a - b;
        }
        BARRIER();
    }
    float r = hv[t] * TQ_ISQ;
    out[h * TQ_D + t] = sign[t >> 5] >> (t & 31) & 1 ? -r : r;
}
