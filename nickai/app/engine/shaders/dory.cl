// Dory 2.0 kernels for the PS4 GPU (GCN gfx701): a looped decoder of gated delta product (GDP) layers, attention
// without position encoding and squared-ReLU MLPs. The middle layers run K times (K = 1..4) with the same weights;
// scales and shifts that depend only on (loop, K) are computed by the CPU once and passed as vectors.
// Every kernel takes `rows` consecutive tokens, so one token is just rows = 1. Shared: common.h, attn.h, prefill.h.
#define HEAD_DIM 128
#define ROPE_DIM HEAD_DIM
#define ATTN_NO_ROPE
#define ATTN_NO_QK_NORM
#define V_INT8                     // values int8; keys fp16, or int8 with DORY_K8
#ifdef DORY_K8
#define DENSE_INT8_K
#endif
#define DENSE_RUNTIME_STRIDE       // the cache's length is an argument
#define DENSE_GQA
#define DORY
#include "common.h"
#include "attn.h"
#ifdef DORY_TQ
#include "dory_tq.h"
kernel void dory2_tq(global uint* marker) { marker[0] = 4; }
#endif
#include "prefill.h"

kernel void dory2(global uint* marker) { marker[0] = 2; }
#ifdef DORY_K8
kernel void dory2_k8(global uint* marker) { marker[0] = 8; }   // tells the engine the keys' size
#endif

// ---- gated delta product ----------------------------------------------------------------------------------------
// One matrix gives x = [v 3 x 96 x 32 | k 3 x 8 x 64 | q 8 x 64 | z 96 x 32 | b 3 x 96 | a 96]; v, k and q then go
// through conv_silu_rows. Value head h (key head h / 12) keeps S [64 k][32 v]:
//   S *= exp(-exp(A_log) softplus(a + dt));  three times: S += k_j ((v_j - S^T k_j) sigmoid(b_j))^T;  o = S^T q / 8
// The state decays once per token, not once per step.
#define PK 64
#define PV 32
#define PH 96
#define PKH 8
#define PM 3
#define P_K (PM * PH * PV)
#define P_Q (P_K + PM * PKH * PK)
#define P_Z (P_Q + PKH * PK)
#define P_B (P_Z + PH * PV)
#define P_A (P_B + PM * PH)

// Group = value head, one wave: thread t owns state column t & 31, key rows 32 (t >> 5) .. + 31, in registers.
// out[row][h][v] = o * silu(z). negA = -exp(A_log).
kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void gdp_rows(global const float* x, global const float* negA, global const float* dt_bias, global float* S_all,
              global float* out, uint ldx, uint rows) {
    local float ks[PK];
    local float red[64];
    uint h = GID, t = LID, kh = h / (PH / PKH), vi = t & 31, k0 = t & 32;
    global float* S = S_all + (ulong)h * PK * PV + k0 * PV + vi;
    float st[32];
#pragma unroll
    for (uint i = 0; i < 32; i++) st[i] = S[i * PV];
    float Ah = negA[h], dth = dt_bias[h];
    for (uint r = 0; r < rows; r++) {
        global const float* xr = x + (ulong)r * ldx;
        float sp = xr[P_A + h] + dth;
        sp = sp > 20.0f ? sp : __builtin_log2f(1.0f + exp_(sp)) * 0.69314718f;   // softplus
        float decay = exp_(Ah * sp);
#pragma unroll
        for (uint i = 0; i < 32; i++) st[i] *= decay;
        for (uint j = 0; j <= PM; j++) {                 // j = PM: the read with q
            float val = j < PM ? xr[P_K + (j * PKH + kh) * PK + t] : xr[P_Q + kh * PK + t];
            red[t] = val * val;
            BARRIER();
            for (uint s = 32; s > 0; s >>= 1) {
                if (t < s) red[t] += red[t + s];
                BARRIER();
            }
            ks[t] = val * rsq(red[0] + 1e-6f);
            BARRIER();
            float dot = 0.0f;
#pragma unroll
            for (uint i = 0; i < 32; i++) dot += st[i] * ks[k0 + i];
            red[t] = dot;
            BARRIER();
            dot = red[vi] + red[vi + 32];
            BARRIER();
            if (j < PM) {
                float d = (xr[(j * PH + h) * PV + vi] - dot) / (1.0f + exp_(-xr[P_B + j * PH + h]));
#pragma unroll
                for (uint i = 0; i < 32; i++) st[i] += ks[k0 + i] * d;
            } else if (t < PV) {
                float z = xr[P_Z + h * PV + t];
                out[(ulong)r * (PH * PV) + h * PV + t] = dot * 0.125f * (z / (1.0f + exp_(-z)));
            }
        }
    }
#pragma unroll
    for (uint i = 0; i < 32; i++) S[i * PV] = st[i];
}

// RMS norm over the 384 values of each key head's 12 value heads. Groups = rows x 8.
kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void gdp_norm_rows(global float* out, global const float* w, float eps) {
    local float red[64];
    const uint n = PH * PV / PKH;
    uint t = LID;
    global float* o = out + (ulong)GID * n;
    global const float* wg = w + (GID % PKH) * n;
    float ss = 0.0f;
    for (uint i = t; i < n; i += 64) ss += o[i] * o[i];
    red[t] = ss;
    BARRIER();
    for (uint s = 32; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        BARRIER();
    }
    float r = rsq(red[0] / (float)n + eps);
    for (uint i = t; i < n; i += 64) o[i] = o[i] * r * wg[i];
}

// ---- element-wise steps over n x rows values; vectors of n are the same for every row ----------------------------
#define EACH(n)                       \
    uint i = GID * 256 + LID;         \
    if (i >= (n) * rows) return;      \
    uint c = i % (n);

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void relu2_rows(global float* x, uint n, uint rows) {
    EACH(n)
    (void)c;
    float v = __builtin_fmaxf(x[i], 0.0f);
    x[i] = v * v;
}

// y = x * scale + shift (scale = 1 + gamma)
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void film_rows(global float* x, global const float* scale, global const float* shift, uint n, uint rows) {
    EACH(n)
    x[i] = x[i] * scale[c] + shift[c];
}

// x *= g: the adapter's gate between its two matrices
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void scale_rows(global float* x, global const float* g, uint n, uint rows) {
    EACH(n)
    x[i] *= g[c];
}

// x += y * g: the layer's output into the stream (g = 1 + gate; all ones in the input block)
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void add_scaled_rows(global float* x, global const float* y, global const float* g, uint n, uint rows) {
    EACH(n)
    x[i] += y[i] * g[c];
}

// li = state + h_in: what a loop starts from
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void loop_input_rows(global const float* state, global const float* h_in, global float* li, uint n, uint rows) {
    EACH(n)
    (void)c;
    li[i] = state[i] + h_in[i];
}

// state += sigmoid(p) * a * (x - state), with p = W li + bias and a = softplus(base_alpha) * exit gate
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void loop_update_rows(global float* state, global const float* x, global const float* p, global const float* bias,
                      global const float* a, uint n, uint rows) {
    EACH(n)
    state[i] += a[c] / (1.0f + exp_(-(p[i] + bias[c]))) * (x[i] - state[i]);
}
