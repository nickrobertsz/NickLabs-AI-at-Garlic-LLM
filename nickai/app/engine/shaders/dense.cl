// PMD1 dense decoder. The shape-specific marker prevents using the wrong KV stride or normalization.
#define ROPE_DIM HEAD_DIM
#define DENSE_RUNTIME_STRIDE
#define DENSE_GQA
#include "common.h"
#include "attn.h"

kernel void DENSE_MARKER(global uint* marker) { marker[0] = HEAD_DIM; }

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void embed_q8b(global const schar* q, global const half_t* scales, global const uint* last, uint forced,
               global float* x, uint cols) {
    ulong row = (ulong)(forced != NO_TOKEN ? forced : *last) * cols;
    for (uint i = LID; i < cols; i += 256) x[i] = (float)q[row + i] * (float)scales[(row + i) / 32];
}

// One wave reduces one row. Keep global addresses 64-bit for matrices larger than 2 GiB.
kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void matvec_q8b(global const schar* q, global const half_t* scales, global const float* x, global float* y,
                uint cols) {
    local float sums[64];
    ulong row = (ulong)GID * cols;
    float sum = 0;
    for (uint i = LID; i < cols; i += 64) sum += (float)q[row + i] * (float)scales[(row + i) / 32] * x[i];
    sums[LID] = sum;
    BARRIER();
    for (uint stride = 32; stride; stride >>= 1) {
        if (LID < stride) sums[LID] += sums[LID + stride];
        BARRIER();
    }
    if (!LID) y[GID] = sums[0];
}

#include "prefill.h"

// One wave per output feature and tile of eight prompt tokens. Preserve the
// column walk and binary reduction of matvec_q8b, sharing each weight load.
#define Q8_ROWS 8
kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void mm_q8b_rows(global const schar* q, global const half_t* scales, global const float* x,
                 global float* y, uint cols, uint rows, uint n, uint accumulate) {
    local float part[Q8_ROWS][64];
    uint tiles = (n + Q8_ROWS - 1) / Q8_ROWS;
    uint out = GID / tiles, first = GID % tiles * Q8_ROWS;
    uint count = n - first < Q8_ROWS ? n - first : Q8_ROWS;
    float sums[Q8_ROWS] = {0};
    for (uint c = LID; c < cols; c += 64) {
        ulong i = (ulong)out * cols + c;
        float w = (float)q[i] * (float)scales[i / 32];
#pragma unroll
        for (uint r = 0; r < Q8_ROWS; r++)
            if (r < count) sums[r] += w * x[(ulong)(first + r) * cols + c];
    }
    for (uint r = 0; r < count; r++) part[r][LID] = sums[r];
    BARRIER();
    for (uint stride = 32; stride; stride >>= 1) {
        if (LID < stride)
            for (uint r = 0; r < count; r++) part[r][LID] += part[r][LID + stride];
        BARRIER();
    }
    if (LID < count) {
        ulong i = (ulong)(first + LID) * rows + out;
        y[i] = accumulate ? y[i] + part[LID][0] : part[LID][0];
    }
}

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void add_bias_rows(global float* x, global const float* bias, uint width, uint n) {
    uint i = GID * 256 + LID;
    if (i < n * width) x[i] += bias[i % width];
}
