// SPDX-License-Identifier: GPL-3.0-or-later
// What the model is doing right now, for the screen. Written by the backend, read by the drawing thread; plain counters, no locks.
#pragma once
#include "nclock.hpp"
#include <atomic>
namespace nlive {
enum Phase { Idle, Reading, Thinking, Writing };
struct Live {
    std::atomic<int> phase{Idle}, prompt{0}, cached{0}, read{0}, written{0}, thought{0}, limit{0};
    std::atomic<double> since{0}, phase_since{0};   // app clock: start of the request, start of the phase
    void to(Phase p) { if (phase.exchange(p) != p) phase_since = nclock::mono_s(); }
    void begin(int tokens, int lim) { prompt = tokens; limit = lim; cached = read = written = thought = 0; since = nclock::mono_s(); to(Reading); }
};
inline Live live;
struct Done { ~Done() { live.to(Idle); } };   // whatever ends a request, the screen goes back to idle
}
