// The real engine file chat/engine_dory.inc on the PC: memory, index and command functions are small stand-ins, and
// dispatch() runs the kernel body of shaders/ at once on the CPU. Only the Q4 products are plain C here (the kernels are
// the ones the 9B uses). Checks what the console would do: arguments, order, states, caches, batches.
#include <cmath>
#include <coroutine>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
extern "C" {
#include "engine.h"
}
#include <tuple>
using uint = unsigned; using ulong = unsigned long; using uchar = unsigned char; using ushort = unsigned short; using schar = signed char; using half_t = _Float16;
struct Lane {
    struct promise_type {
        Lane get_return_object() { return {std::coroutine_handle<promise_type>::from_promise(*this)}; }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() {}
        void unhandled_exception() { std::abort(); }
    };
    std::coroutine_handle<promise_type> h;
};
static thread_local uint LID, GID;
#define BARRIER() co_await std::suspend_always{}
#define global
#define local static thread_local
static float rsq(float x) { return 1.f / std::sqrt(x); }
static float exp_(float x) { return std::exp2(x * 1.44269504f); }
#define NO_TOKEN 0xFFFFFFFFu
#include "engine_bodies.inc"
#undef local
#undef global
template <class K, class... A> static void launch(uint W, uint groups, K k, A... a) {
#pragma omp parallel for
    for (uint g = 0; g < groups; g++) {
        GID = g;
        std::vector<Lane> l(W);
        for (LID = 0; LID < W; LID++) l[LID] = k(a...);
        do {
            for (LID = 0; LID < W; LID++) l[LID].h.resume();
            for (auto& x : l) if (x.h.done() != l[0].h.done()) std::abort();
        } while (!l[0].h.done());
        for (auto& x : l) x.h.destroy();
    }
}
#define PF_ROWS 32
#undef ATT_BLOCK
#define ATT_BLOCK 64
static void fail(Engine* e, const char* f, ...) { va_list a; va_start(a, f); vsnprintf(e->error, sizeof e->error, f, a); va_end(a); fprintf(stderr, "%s\n", e->error); }
static uint64_t gpu_alloc(Engine* e, uint64_t size) {
    uint64_t off = (e->next + 255) & ~255ull;
    if (off + size > e->mem_size) return 0;
    e->next = off + size; return (uint64_t)(uintptr_t)(e->mem + off);
}
static const GpuKernel* kernel(Engine* e, const char* name) {
    for (int i = 0; i < e->nk; i++) if (!strcmp(e->k[i].name, name)) return &e->k[i];
    fail(e, "kernel %s missing", name); return nullptr;
}
static uint32_t attention_groups(const Engine* e, uint32_t blocks) { return blocks * e->n_kv * ((e->n_heads / e->n_kv + 3) / 4); }
static uint64_t W(Engine* e, uint32_t i) { return e->model + e->t[i].off; }
static void begin(Engine* e) { e->kargs_used = 0; e->ndw = 0; }
static int submit(Engine* e) { return e->ndw * 40 > (4u << 20) / 4 - 512 || e->kargs_used > e->kargs_cap ? -1 : 0; }   // fits the console's buffers
static uint64_t args_v(Engine* e, const char* spec, ...) {
    uint32_t off = (e->kargs_used + 63) & ~63u, pos = 0; uint8_t* p = e->kargs + off; va_list ap; va_start(ap, spec);
    for (const char* s = spec; *s; s++) {
        if (*s == 'p') { pos = (pos + 7) & ~7u; uint64_t v = va_arg(ap, uint64_t); memcpy(p + pos, &v, 8); pos += 8; }
        else if (*s == 'u') { uint32_t v = va_arg(ap, uint32_t); memcpy(p + pos, &v, 4); pos += 4; }
        else { float v = (float)va_arg(ap, double); memcpy(p + pos, &v, 4); pos += 4; }
    }
    va_end(ap); e->kargs_used = off + pos; return (uint64_t)(uintptr_t)p;
}
#define NARGS_(_1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, N, ...) N
#define NARGS(...) NARGS_(__VA_ARGS__, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
#define args(e, spec, ...) (sizeof(char[sizeof(spec) - 1 == NARGS(__VA_ARGS__) ? 1 : -1]) ? args_v(e, spec, __VA_ARGS__) : 0)
struct A {   // reads a kernel's arguments by its own C signature
    uint8_t* b; uint32_t o = 0;
    template <class T> T get() { o = (o + sizeof(T) - 1) & ~(uint32_t)(sizeof(T) - 1); T v; memcpy(&v, b + o, sizeof(T)); o += sizeof(T); return v; }
};
template <class... P> static void run(uint W, uint g, Lane (*k)(P...), uint8_t* b) { A a{b}; std::tuple<P...> t{a.get<P>()...}; std::apply([&](P... p) { launch(W, g, k, p...); }, t); }
static void q4(const uint8_t* w, const half_t* sc, const float* X, float* Y, uint cols, uint rows, uint n, uint acc) {
    uint nb = cols / 32;
#pragma omp parallel for schedule(static)
    for (uint tile = 0; tile < rows / 64; tile++) {
        std::vector<float> s(64 * n, 0.f);
        for (uint b = 0; b < nb; b++) for (uint l = 0; l < 64; l++) {
            ulong at = ((ulong)tile * nb + b) * 64 + l; const uint8_t* q = w + at * 16; float d = (float)sc[at], f[32];
            for (uint j = 0; j < 16; j++) f[j] = ((int)(q[j] & 15) - 8) * d, f[j + 16] = ((int)(q[j] >> 4) - 8) * d;
            for (uint v = 0; v < n; v++) { const float* x = X + (ulong)v * cols + b * 32; float t = 0; for (uint j = 0; j < 32; j++) t += f[j] * x[j]; s[v * 64 + l] += t; }
        }
        for (uint v = 0; v < n; v++) for (uint l = 0; l < 64; l++) { float& y = Y[(ulong)v * rows + tile * 64 + l]; y = acc ? y + s[v * 64 + l] : s[v * 64 + l]; }
    }
}
static void dispatch(Engine* e, const GpuKernel* k, uint64_t ka, uint32_t groups, uint32_t threads) {
    uint8_t* b = (uint8_t*)(uintptr_t)ka; A a{b}; e->ndw++;
#define RUN(n) if (!strcmp(k->name, #n)) return run(threads, groups, n, b);
    KERNELS(RUN)
    if (!strncmp(k->name, "rmsnorm", 7)) {
        auto x = a.get<const float*>(), w = a.get<const float*>(); auto o = a.get<float*>(); uint n = a.get<uint>(); float eps = a.get<float>();
        for (uint r = 0; r < groups; r++, x += n, o += n) { double s = 0; for (uint i = 0; i < n; i++) s += x[i] * x[i]; float f = 1 / std::sqrt((float)(s / n) + eps); for (uint i = 0; i < n; i++) o[i] = x[i] * f * w[i]; }
    } else if (!strcmp(k->name, "sample")) {
        auto l = a.get<const float*>(); uint n = a.get<uint>(); a.get<float>(); a.get<uint>(); auto last = a.get<uint*>(); uint m = 0; for (uint i = 1; i < n; i++) if (l[i] > l[m]) m = i; *last = m;
    } else { fprintf(stderr, "no host version of %s\n", k->name); abort(); }
}
static void matvec(Engine* e, uint32_t i, uint64_t x, uint64_t y) { const Tensor* t = &e->t[i]; e->ndw += 2; q4((uint8_t*)W(e, i), (half_t*)(W(e, i) + t->scales), (float*)x, (float*)y, t->cols, t->rows, 1, 0); }
static void mmr(Engine* e, uint32_t i, uint64_t x, uint64_t y, uint32_t n, uint32_t acc) { const Tensor* t = &e->t[i]; e->ndw++; q4((uint8_t*)W(e, i), (half_t*)(W(e, i) + t->scales), (float*)x, (float*)y, t->cols, t->rows, n, acc); }
#include "engine_dory.inc"
extern "C" {
Engine* host_open(const char* dir, uint64_t mib) {
    Engine* e = (Engine*)calloc(1, sizeof(Engine)); char p[512]; snprintf(p, sizeof p, "%s/model.idx", dir); FILE* f = fopen(p, "rb"); std::vector<uint8_t> d(1 << 20); size_t n = fread(d.data(), 1, d.size(), f); fclose(f);
    uint32_t v[10]; memcpy(v, d.data() + 4, 40); e->n_layers = v[0], e->hidden = v[1], e->inter = v[2], e->n_heads = v[3], e->n_kv = v[4], e->head_dim = v[5], e->vocab = v[6], e->max_seq = v[7], e->eos = v[8];
    memcpy(&e->eps, d.data() + 44, 4); memcpy(&e->weights_size, d.data() + 180, 8); memcpy(&e->n_tensors, d.data() + 188, 4);
    if (memcmp(d.data(), "PMDY", 4) || dory_index(e, d.data(), n)) return nullptr;
    e->mem_size = mib << 20; e->mem = (uint8_t*)mmap(0, e->mem_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); e->kargs_cap = 4 << 20; e->next = 9ull << 20; e->kargs = e->mem;
    snprintf(p, sizeof p, "%s/kernels.bin", dir); f = fopen(p, "rb"); n = fread(d.data(), 1, d.size(), f); fclose(f); uint32_t c; memcpy(&c, d.data() + 4, 4); e->nk = (int)c; for (uint32_t i = 0; i < c; i++) memcpy(e->k[i].name, d.data() + 12 + i * 52, 32);
    if (dory_kernels(e) || dory_memory(e, dory_state_size(e) + (16ull << 20))) return nullptr;
    snprintf(p, sizeof p, "%s/%s", dir, strrchr((const char*)"/dory2-q4.bin", '/') + 1); int fd = open(p, O_RDONLY);
    if (fd < 0 || mmap((void*)e->model, 1, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) == nullptr) return nullptr;
    for (uint64_t at = 0; at < e->weights_size;) { ssize_t r = pread(fd, (void*)(e->model + at), e->weights_size - at, (off_t)at); if (r <= 0) return nullptr; at += (uint64_t)r; }
    dory_reset(e); fprintf(stderr, "arena %lu MiB, used %lu MiB, context %u, snapshot %lu MiB\n", (ulong)mib, e->next >> 20, e->max_seq, dory_state_size(e) >> 20); return e;
}
int host_run(Engine* e, const uint32_t* t, int n, int pos, float* logits, uint32_t* next) { int r = dory_run(e, t, n, pos, 0, 0, next); memcpy(logits, (void*)e->logits, e->vocab * 4); return r; }
void host_loops(Engine* e, int k) { engine_loops(e, k); dory_reset(e); }
// one snapshot at a time, outside the arena: the caches leave less room there than two snapshots need
uint64_t host_save(Engine* e) { static uint8_t* buf; buf = (uint8_t*)realloc(buf, dory_state_size(e) + 256); uint64_t at = ((uint64_t)(uintptr_t)buf + 255) & ~255ull; return buf && !dory_state_copy(e, at, 1) ? at : 0; }
int host_restore(Engine* e, uint64_t at) { return dory_state_copy(e, at, 0); }
}
