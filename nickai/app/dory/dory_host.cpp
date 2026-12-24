// Runs the kernel bodies of shaders/dory.cl on the CPU: each thread of a group is a coroutine that stops at every
// barrier, so all threads reach a barrier before any passes it (method of docs/c09/host_hybrid.cpp).
#include <cmath>
#include <coroutine>
#include <cstdlib>
#include <vector>
using uint = unsigned; using ulong = unsigned long; using half_t = _Float16;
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
#include "dory_bodies.inc"
template <uint W, class K, class... A> void launch(uint groups, K k, A... a) {
#pragma omp parallel for
    for (uint g = 0; g < groups; g++) {
        GID = g;
        std::vector<Lane> l(W);
        for (LID = 0; LID < W; LID++) l[LID] = k(a...);
        do {
            for (LID = 0; LID < W; LID++) l[LID].h.resume();
            for (auto& x : l) if (x.h.done() != l[0].h.done()) std::abort();   // a barrier not reached by all
        } while (!l[0].h.done());
        for (auto& x : l) x.h.destroy();
    }
}
#define G(n, w) (((n) + (w) - 1) / (w))
extern "C" {
void h_conv(float* x, const float* w, float* s, uint n, uint ldx, uint rows) { launch<256>(G(n, 256), conv_silu_rows, x, w, s, n, ldx, rows); }
void h_gdp(const float* x, const float* A, const float* dt, float* S, float* out, uint ldx, uint rows) { launch<64>(PH, gdp_rows, x, A, dt, S, out, ldx, rows); }
void h_gdp_norm(float* o, const float* w, float eps, uint rows) { launch<64>(rows * PKH, gdp_norm_rows, o, w, eps); }
void h_relu2(float* x, uint n, uint rows) { launch<256>(G(n * rows, 256), relu2_rows, x, n, rows); }
void h_film(float* x, const float* a, const float* b, uint n, uint rows) { launch<256>(G(n * rows, 256), film_rows, x, a, b, n, rows); }
void h_scale(float* x, const float* g, uint n, uint rows) { launch<256>(G(n * rows, 256), scale_rows, x, g, n, rows); }
void h_add(float* x, const float* y, const float* g, uint n, uint rows) { launch<256>(G(n * rows, 256), add_scaled_rows, x, y, g, n, rows); }
void h_input(const float* s, const float* h, float* li, uint n, uint rows) { launch<256>(G(n * rows, 256), loop_input_rows, s, h, li, n, rows); }
void h_update(float* s, const float* x, const float* p, const float* b, const float* a, uint n, uint rows) { launch<256>(G(n * rows, 256), loop_update_rows, s, x, p, b, a, n, rows); }
}
