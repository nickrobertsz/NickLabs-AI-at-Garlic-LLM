// SPDX-License-Identifier: GPL-3.0-or-later
// The PS4 side of the dashboard: opens the screen, collects the numbers, draws the panels five and the figures up to thirty times a second. A failure here only
// switches the screen off: it is written to the log and never stops the server.
#pragma once
#include "ndash.hpp"
#include "nflex.hpp"
#include "nlive.hpp"
#include "napi.hpp"
#include "boot_log.hpp"
#ifdef __ORBIS__
#include <orbis/VideoOut.h>
#include <orbis/libkernel.h>
extern "C" { int32_t sceKernelGetCpuTemperature(int32_t*); int32_t sceKernelGetSocSensorTemperature(int32_t, int32_t*); extern const uint8_t dash_pak[], dash_pak_end[]; }
#endif
namespace nvideo {
constexpr int W = 1920, H = 1080, MIB = 16;   // MIB: two pictures of 1920 x 1080, taken from graphics memory before the model loads

// one second of history and the speed of the request that runs now
struct Meter {
    double t = 0, speed = 0; int last = 0, phase = 0; std::vector<float> hist;
    void tick(double now, int ph, int read, int written) {
        const int n = ph == nlive::Reading ? read : written;
        if (ph != phase || n < last) { phase = ph; last = n; t = now; if (ph == nlive::Idle) speed = 0; }
        else if (now - t >= 1) { speed = ph == nlive::Idle ? 0 : (n - last) / (now - t); last = n; t = now; push(); }
        if (ph == nlive::Idle && now - t >= 1) { t = now; push(); }
    }
    void push() { hist.push_back(float(speed)); if (hist.size() > 120) hist.erase(hist.begin()); }
};
inline void collect(Dash& d, napi::Api& api, NativeBackend& be, const NativeConfig& cfg, Meter& m) {
    auto& l = nlive::live; const double now = nclock::mono_s();
    d.now = now; d.phase = l.phase; d.prompt = l.prompt; d.cached = l.cached; d.read = l.read; d.written = l.written; d.thought = l.thought;
    d.phase_s = now - l.phase_since; d.request_s = d.phase ? now - l.since : 0;
    m.tick(now, d.phase, d.read, d.written); d.speed = m.speed; d.speeds = m.hist;
    auto n = api.counts(); d.active = n.active; d.queued = n.queued; d.requests = n.requests; d.errors = n.errors; d.tokens_in = n.in; d.tokens_out = n.out;
    d.address = api.interface_ip.empty() ? "" : api.interface_ip + ":" + std::to_string(cfg.port);
    static double slow = -9; if (now - slow < 1) return; slow = now;   // the rest once a second
    d.model = be.loaded(); d.context = int(be.ctx_limit()); d.context_used = d.phase ? d.read + d.written : d.context_used; if (d.model.empty()) d.context_used = 0;
    Json t = be.telemetry(); d.loops = t.value("loops", 0); d.gpu_mib = t.value("gpu_reserved_bytes", 0.0) / 1048576; d.free_ram_mib = double(nflex::free_mib());
    d.problem = t.value("gpu_fenced", false) ? "The graphics chip stopped answering: " + t.value("fence_reason", std::string("unknown reason")) : "";
    d.agent = n.gpu.value("speaking", std::string()); if (d.agent == "anonymous") d.agent.clear();
    Json lines = api.log.tail(8); d.log.clear();
    for (auto& x : lines) { std::string v = x.get<std::string>(); d.log.push_back(v.size() > 20 && v[10] == 'T' ? v.substr(11, 8) + v.substr(v.find(' ')) : v); }
    std::time_t e = std::time(nullptr); (void)e; d.clock.clear();   // the console's clock is UTC: no local time is shown
#ifdef __ORBIS__
    d.gpu_total_mib = double(sceKernelGetDirectMemorySize() >> 20); int32_t v = 0;
    d.cpu_c = sceKernelGetCpuTemperature(&v) == 0 && v > 0 && v < 130 ? v : 0; v = 0; d.soc_c = sceKernelGetSocSensorTemperature(0, &v) == 0 && v > 0 && v < 130 ? v : 0;
#endif
}
#ifdef __ORBIS__
struct Screen { int handle = -1, cur = 0; int64_t frame = 1; uint32_t* fb[2]{}; };
inline Screen& screen() { static Screen s; return s; }
// before the model loads: it takes all graphics memory that is left
inline bool open(std::string& why) {
    auto& s = screen(); auto no = [&](const char* w, int rc) { char b[90]; snprintf(b, sizeof b, "%s 0x%08x", w, unsigned(rc)); why = b; return false; };
    s.handle = sceVideoOutOpen(ORBIS_VIDEO_USER_MAIN, ORBIS_VIDEO_OUT_BUS_MAIN, 0, nullptr); if (s.handle < 0) return no("open", s.handle);
    off_t off = 0; void* mem = nullptr; const size_t size = size_t(MIB) << 20;
    int rc = sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), size, 0x200000, 3, &off); if (rc) { sceVideoOutClose(s.handle); return no("memory", rc); }
    rc = sceKernelMapDirectMemory(&mem, size, 0x33, 0, off, 0x200000); if (rc) { sceKernelReleaseDirectMemory(off, size); sceVideoOutClose(s.handle); return no("map", rc); }
    s.fb[0] = (uint32_t*)mem; s.fb[1] = s.fb[0] + W * H;
    OrbisVideoOutBufferAttribute a{}; sceVideoOutSetBufferAttribute(&a, 0x80000000, 1, 0, W, H, W);
    rc = sceVideoOutRegisterBuffers(s.handle, 0, (void**)s.fb, 2, &a); if (rc < 0) { sceKernelMunmap(mem, size); sceKernelReleaseDirectMemory(off, size); sceVideoOutClose(s.handle); return no("buffers", rc); }
    sceVideoOutSetFlipRate(s.handle, 0); return true;
}
inline void run(napi::Api& api, NativeBackend& be, const NativeConfig& cfg) {
    auto& s = screen(); Pack pack{dash_pak, size_t(dash_pak_end - dash_pak)};
    auto canvas = std::make_unique<Canvas>(W, H); auto art = std::make_unique<Art>(); art->load(pack, *canvas);
    Dash d; d.build = NATIVE_BUILD; d.version = NATIVE_VERSION; Meter m; int slow = 0;
    api.log.add("INFO", "screen on, free memory " + std::to_string(nflex::free_mib()) + " MiB");
    double panels = -9, spent = 0; int fresh = 0, count = 0, wait = 33;
    for (;;) {
        const double t0 = nclock::mono_s(); if (t0 - panels >= .2) { panels = t0; collect(d, api, be, cfg, m); draw_panels(*canvas, d, *art); fresh = 2; }
        if (fresh > 0) { fresh--; std::memcpy(s.fb[s.cur], canvas->px.data(), size_t(W) * H * 4); }   // both pictures get the new panels
        art->play.draw(d, t0, mood(d)); art->play.show(s.fb[s.cur], W, PLAY_X, PLAY_Y, art->under);
        const double cost = nclock::mono_s() - t0; spent += cost;
        if (++count == 300) { const int ms10 = int(spent / count * 10000); if (!slow++ || ms10 > 400) { if (slow < 4) api.log.add("INFO", "screen: a picture takes " + std::to_string(ms10 / 10) + "." + std::to_string(ms10 % 10) + " ms"); } wait = ms10 > 400 ? 100 : 33; count = 0; spent = 0; }   // too slow: fewer pictures, never slower answers
        int rc = sceVideoOutSubmitFlip(s.handle, s.cur, ORBIS_VIDEO_OUT_FLIP_VSYNC, s.frame); if (rc < 0) { api.log.add("WARN", "screen off: flip " + std::to_string(rc)); return; }
        for (int i = 0; i < 50 && sceVideoOutIsFlipPending(s.handle) > 0; i++) std::this_thread::sleep_for(std::chrono::milliseconds(4));
        s.cur ^= 1; s.frame++;
        std::this_thread::sleep_for(std::chrono::milliseconds(std::max(5, int(wait - (nclock::mono_s() - t0) * 1000))));
    }
}
#endif
}
