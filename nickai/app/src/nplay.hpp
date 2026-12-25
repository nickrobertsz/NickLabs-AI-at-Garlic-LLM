// SPDX-License-Identifier: GPL-3.0-or-later
// Labito and Garlico live in the right quarter of the dashboard: jointed figures that play, chat, dance and sleep.
// Everything is decided while it runs, so no two games are the same. Only draws; it never touches the server.
#pragma once
#include "nscreen.hpp"
#include "ndashdata.hpp"
#include <random>
constexpr float DEG = 3.14159265f / 180;
struct Play {
    enum Kind { FOOTBALL, TENNIS, DANCE, CHAT, IDEA, BOOK, SLEEP, HOT, ALARM, KINDS };
    enum Mood { NEUTRAL, HAPPY, WORRIED, ANGRY };
    static constexpr int W = 456, H = 1012;
    struct Part { Image m; float px = 0, py = 0; };
    Canvas c{W, H}; std::map<std::string, Part> part; Part back[4][16], front[4][16], shut[4][16]; Image scene[4]; uint32_t rnd = 1; bool ok = false;
    // ---- small tools -------------------------------------------------------------------------------------------------------
    uint32_t next() { rnd ^= rnd << 13; rnd ^= rnd >> 17; rnd ^= rnd << 5; return rnd; }
    float roll(float a = 0, float b = 1) { return a + (b - a) * float(next() % 100000) / 100000.f; }
    bool chance(float p) { return roll() < p; }
    static float mix(float a, float b, float t) { return a + (b - a) * t; }
    static float ease(float t) { t = std::max(0.f, std::min(1.f, t)); return t * t * (3 - 2 * t); }
    void oval(float x, float y, float rx, float ry, float deg, uint32_t col) {
        const float k = cosf(deg * DEG), s = sinf(deg * DEG), r = std::max(rx, ry) + 1, q = std::min(rx, ry);
        for (int j = int(y - r); j <= int(y + r) + 1; j++) for (int i = int(x - r); i <= int(x + r) + 1; i++) { float dx = i - x, dy = j - y, u = (dx * k + dy * s) / rx, v = (dy * k - dx * s) / ry, d = sqrtf(u * u + v * v); if (d < 1 + 1 / q) c.blend(i, j, col, int(255 * std::max(0.f, std::min(1.f, (1 - d) * q + .5f)))); }
    }
    void glow(float x, float y, float rx, float ry, uint32_t col, float power) {   // soft light
        for (int j = std::max(0, int(y - ry)); j <= std::min(H - 1, int(y + ry)); j++) { const float v = (j - y) / ry, e = 1 - v * v; if (e <= 0) continue; const float half = rx * sqrtf(e), k = 1 / (rx * rx), pw = 256 * power * float(col >> 24) / 255; const uint32_t rb = col & 0xFF00FF, g = col & 0xFF00; uint32_t* d = &c.px[size_t(j) * W];
            for (int i = std::max(0, int(x - half) + 1), n = std::min(W - 1, int(x + half)); i <= n; i++) { const float q = e - (i - x) * (i - x) * k; const uint32_t a = uint32_t(std::max(0.f, std::min(256.f, pw * q * q))), o = d[i]; d[i] = 0xFF000000u | (((rb * a + (o & 0xFF00FF) * (256 - a)) >> 8) & 0xFF00FF) | (((g * a + (o & 0xFF00) * (256 - a)) >> 8) & 0xFF00); } }
    }
    void quad(std::array<float, 8> p, uint32_t col) {   // convex, corners clockwise
        float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f; for (int i = 0; i < 4; i++) { x0 = std::min(x0, p[i * 2]); x1 = std::max(x1, p[i * 2]); y0 = std::min(y0, p[i * 2 + 1]); y1 = std::max(y1, p[i * 2 + 1]); }
        for (int y = std::max(0, int(y0)); y <= std::min(H - 1, int(y1) + 1); y++) for (int x = std::max(0, int(x0)); x <= std::min(W - 1, int(x1) + 1); x++) { float a = 1; for (int i = 0; i < 4; i++) { float ax = p[i * 2], ay = p[i * 2 + 1], bx = p[(i * 2 + 2) % 8] - ax, by = p[(i * 2 + 3) % 8] - ay, L = sqrtf(bx * bx + by * by); if (L > .01f) a = std::min(a, (bx * (y - ay) - by * (x - ax)) / L + .5f); } if (a > 0) c.blend(x, y, col, int(255 * a)); }
    }
    // picture with its pivot at (X, Y), turned clockwise; colours are already multiplied with the transparency
    void sprite(const Part& p, float X, float Y, float deg = 0, float sx = 1, float sy = 1) {
        const Image& m = p.m; if (!m.w || sx < .05f || sy < .05f || !std::isfinite(X + Y + deg)) return;
        const float k = cosf(deg * DEG), s = sinf(deg * DEG); float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
        for (int i = 0; i < 4; i++) { float u = ((i & 1 ? m.w : 0) - p.px) * sx, v = ((i & 2 ? m.h : 0) - p.py) * sy, x = X + u * k - v * s, y = Y + u * s + v * k; x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y); }
        const int du = int(k / sx * 65536), dv = int(-s / sy * 65536);
        for (int y = std::max(0, int(floorf(y0))); y <= std::min(H - 1, int(y1) + 1); y++) {
            const float ey = y - Y; float lo = x0, hi = x1 + 1; auto cut = [&](float slope, float off, float n) { if (fabsf(slope) < 1e-5f) { if (off < -1 || off > n) hi = lo - 9; return; } float p = (-1 - off) / slope, q = (n - off) / slope; if (p > q) std::swap(p, q); lo = std::max(lo, X + p); hi = std::min(hi, X + q); };
            cut(k / sx, ey * s / sx + p.px, float(m.w)); cut(-s / sy, ey * k / sy + p.py, float(m.h)); const int a = std::max(0, int(floorf(lo))), b = std::min(W - 1, int(ceilf(hi))); if (a > b) continue; const float ex = a - X;
            int u = int(((ex * k + ey * s) / sx + p.px) * 65536), v = int(((ey * k - ex * s) / sy + p.py) * 65536); uint32_t* d = &c.px[size_t(y) * W];
            for (int x = a; x <= b; x++, u += du, v += dv) {
                const int iu = u >> 16, iv = v >> 16; if (iu < -1 || iv < -1 || iu >= m.w || iv >= m.h) continue;
                uint32_t A, B, C, D; if (iu >= 0 && iv >= 0 && iu + 1 < m.w && iv + 1 < m.h) { const uint32_t* q = &m.px[size_t(iv) * m.w + iu]; A = q[0]; B = q[1]; C = q[m.w]; D = q[m.w + 1]; if (!(A | B | C | D)) continue; if (A == B && C == D && A == C && A >> 24 == 255) { d[x] = A; continue; } }
                else { auto at = [&](int i, int j) { return i < 0 || j < 0 || i >= m.w || j >= m.h ? 0u : m.px[size_t(j) * m.w + i]; }; A = at(iu, iv); B = at(iu + 1, iv); C = at(iu, iv + 1); D = at(iu + 1, iv + 1); if (!(A | B | C | D)) continue; }
                const uint32_t fx = (u >> 8) & 255, fy = (v >> 8) & 255, w3 = fx * fy >> 8, w2 = fy - w3, w1 = fx - w3, w0 = 256 - w1 - w2 - w3;
                const uint32_t rb = (((A & 0xFF00FF) * w0 + (B & 0xFF00FF) * w1 + (C & 0xFF00FF) * w2 + (D & 0xFF00FF) * w3) >> 8) & 0xFF00FF, ag = ((A >> 8 & 0xFF00FF) * w0 + (B >> 8 & 0xFF00FF) * w1 + (C >> 8 & 0xFF00FF) * w2 + (D >> 8 & 0xFF00FF) * w3) >> 8 & 0xFF00FF;
                const uint32_t al = ag >> 16, n = 256 - al - (al >> 7), o = d[x]; if (!al) continue;
                d[x] = 0xFF000000u | (rb + (((o & 0xFF00FF) * n >> 8) & 0xFF00FF)) | ((ag & 0xFF) << 8) + (((o & 0xFF00) * n >> 8) & 0xFF00);
            }
        }
    }
    static void premultiply(Image& m) { for (auto& p : m.px) { uint32_t a = p >> 24; p = a << 24 | (((p & 0xFF0000) >> 16) * a / 255) << 16 | (((p & 0xFF00) >> 8) * a / 255) << 8 | ((p & 0xFF) * a / 255); } }
    // ---- the two figures ------------------------------------------------------------------------------------------------------
    struct Pose { float x = 0, y = 0, lean = 0, squash = 1, head = 0, arm = 0, arm2 = 0, leg = 0; int mood = NEUTRAL; bool kit = false, sleep = false; };   // x, y: between the feet
    static constexpr uint32_t LIGHT[4] = {0xFF35B8FF, 0xFF35E86A, 0xFFFFC23A, 0xFFFF4A3C};
    struct Body { Play& p; const Pose& q; float hx, hy; float k = cosf(q.lean * DEG), s = sinf(q.lean * DEG), sx = 2 - q.squash;   // hx, hy: from the feet to the anchor
        void put(const Part& m, float x, float y, float deg = 0) const { x = (x + hx) * sx; y = (y + hy) * q.squash; p.sprite(m, q.x + x * k - y * s, q.y + x * s + y * k, q.lean + deg, sx, q.squash); }
        void put(const char* n, float x = 0, float y = 0, float deg = 0) const { put(p.part[n], x, y, deg); }
        std::pair<float, float> at(float x, float y) const { x = (x + hx) * sx; y = (y + hy) * q.squash; return {q.x + x * k - y * s, q.y + x * s + y * k}; } };
    double now = 0, blinkL = 3, blinkG = 5; float turn = 0;
    void shadow(float x, float y, float up = 0) { glow(x, y + 2, 110 - up * .2f, 24 - up * .04f, 0xFF000008, .75f); }
    Body labito(const Pose& q) {
        Body b{*this, q, 0, q.kit ? -307.f : -273.f}; const int f = int(turn) & 15, m = q.mood & 3; const bool shutEyes = q.sleep || (now > blinkL && now < blinkL + .15); if (now > blinkL + .15) blinkL = now + roll(2, 6);
        auto o = b.at(0, 0); glow(o.first, o.second, 178, 178, LIGHT[m], q.sleep ? .10f : .24f + .05f * sinf(float(now) * 2.4f));
        b.put(back[m][f], 0, 95, q.head);
        if (q.kit) { b.put("lf-arm2", 50, 120, q.arm2); b.put("lf-base"); b.put("lf-leg", 43, 191, q.leg); b.put("lf-torso"); b.put("lf-arm", -38, 117, q.arm); }
        else { b.put("ls-body"); b.put("ls-arm", 53, 118, q.arm2); }
        b.put(front[m][f], 0, 95, q.head); if (shutEyes) b.put(shut[m][f], 0, 95, q.head); return b;
    }
    Body garlico(const Pose& q) {
        Body b{*this, q, 0, q.kit ? -163.f : -160.f}; const bool shutEyes = now > blinkG && now < blinkG + .15; if (now > blinkG + .15) blinkG = now + roll(2, 6);
        const char* n = q.sleep ? "g-sleep" : q.mood == WORRIED ? (shutEyes ? "g-worried-blink" : "g-worried") : q.mood == ANGRY ? (shutEyes ? "g-angry-blink" : "g-angry") : shutEyes ? "g-happy-blink" : "g-happy";
        if (q.kit) { b.put("gf-arm", -61, 14, q.arm); b.put("gf-base"); b.put("gf-leg", -40, 74, q.leg); b.put("gf-torso"); b.put("gf-arm2", 32, 12, q.arm2); b.put(n, 0, 0, q.head); }
        else { b.put("gs-body"); b.put(n, 18, 8, q.head); b.put("gs-arm", -48, 10, q.arm); }
        return b;
    }
    Pose rest(int who, bool kit) {   // standing and breathing; who: 0 Labito, 1 Garlico
        Pose q; q.kit = kit; q.x = who ? (kit ? 296 : 290) : (kit ? 160 : 166); q.y = who ? 958 : 520; const float t = float(now) * (who ? 2.1f : 1.8f) + who; q.squash = 1 + .010f * sinf(t); q.head = 2.2f * sinf(t * .5f); q.mood = who ? HAPPY : NEUTRAL; if (kit) { if (who) q.arm = 8 * sinf(t); else { q.leg = 52; q.arm2 = 30 + 5 * sinf(t); } } return q;
    }
    void jump(Pose& q, float t, float high = 46) { float u = fabsf(sinf(t * 6)); q.y -= high * u; q.squash *= .95f + .07f * u; q.arm2 += q.kit ? -50 * u : -30 * u; q.arm += 35 * u; q.head += 4 * sinf(t * 6); }
    void sulk(Pose& q, float t) { q.head += 7 + 2 * sinf(t * 3); q.squash *= .965f; q.arm -= q.kit ? 30 : 0; }
    // ---- text ---------------------------------------------------------------------------------------------------------------------
    void bubble(const std::string& s, float x, float y, float tail, bool down, float show = 1) {   // y: top edge; tail: x of its tip
        std::vector<std::string> l{""}; std::string w; for (char ch : s + " ") if (ch == ' ') { std::string n = l.back().empty() ? w : l.back() + " " + w; if (!l.back().empty() && c.width(n, 25, true) > 262) l.push_back(w); else l.back() = n; w.clear(); } else w += ch;
        int wide = 0; for (auto& i : l) wide = std::max(wide, c.width(i, 25, true)); const int bw = wide + 36, bh = int(l.size()) * 30 + 22; x = std::max(8.f, std::min(x - bw / 2.f, W - 8.f - bw)); y += (1 - ease(show * 4)) * 10;
        const float ty = down ? y + bh - 2 : y + 2, tip = down ? ty + 20 : ty - 20, tx = std::max(x + 34, std::min(tail, x + bw - 34)); if (down) quad({tx - 13, ty, tx + 13, ty, tail + 1, tip, tail - 1, tip}, 0xFFF4F7FF); else quad({tail - 1, tip, tail + 1, tip, tx + 13, ty, tx - 13, ty}, 0xFFF4F7FF);
        c.panel(int(x), int(y), bw, bh, 16, 0xFFF4F7FF); for (size_t i = 0; i < l.size(); i++) c.text(int(x) + 18, int(y) + 10 + int(i) * 30, l[i], 25, 0xFF14213F, true);
    }
    void title(const std::string& s, uint32_t col = 0xFFF2F6FF) { int w = c.width(s, 28, true); c.panel((W - w) / 2 - 20, 18, w + 40, 46, 23, 0xB0061230); c.text((W - w) / 2, 26, s, 28, col, true); }
    struct Bit { float x, y, vx, vy, t; uint32_t col; }; std::vector<Bit> bits;
    void party(float x, float y) { static constexpr uint32_t C[6] = {0xFFFFD23A, 0xFF4FD37A, 0xFF4FA8FF, 0xFFFF6B8A, 0xFFFFFFFF, 0xFFB98CFF}; for (int i = 0; i < 46 && bits.size() < 160; i++) bits.push_back({x, y, roll(-190, 190), roll(-430, -90), roll(1.4f, 2.6f), C[next() % 6]}); }
    void confetti(float dt) { for (auto& b : bits) { b.t -= dt; b.vy += 420 * dt; b.vx *= 1 - .8f * dt; b.x += b.vx * dt; b.y += b.vy * dt; const float a = b.t * 9 + b.x * .05f; oval(b.x, b.y, 5, 1.2f + 2.4f * fabsf(sinf(a)), a * 40, b.col); } bits.erase(std::remove_if(bits.begin(), bits.end(), [](const Bit& b) { return b.t <= 0 || b.y > H + 10; }), bits.end()); }
    // ---- football: passes, tricks, mistakes ---------------------------------------------------------------------------------------------
    struct { int has = 0, what = 0, touches = 0, n = 0; float t = 0, T = 1, spin = 0, bend = 0, high = 100; int goals[2]{}; } fb;   // what: 0 pass, 1 tricks, 2 missed, 3 on the head
    static constexpr float FOOT[2][2] = {{322, 432}, {146, 868}};   // where the ball is met
    void football_next() {
        auto& f = fb; f.t = 0; f.bend = roll(-70, 50);
        if (f.what == 0) { f.has ^= 1; if (chance(.38f)) { f.what = 1; f.n = 2 + int(next() % 6); f.touches = 0; f.T = .62f; f.high = roll(70, 190); } else f.T = roll(.95f, 1.3f); }
        else if (f.what == 1) { if (++f.touches < f.n) { f.high = roll(70, 200); f.T = .5f + f.high / 900; return; } f.what = 0; f.T = roll(.95f, 1.3f); }
        else { f.what = 0; f.T = roll(1.f, 1.3f); if (f.has == 0) f.has = 0; }
        if (f.what == 0) { float r = roll(); if (r < .13f) { f.what = 2; f.T = 3.2f; f.goals[f.has]++; } else if (r < .20f && f.has == 0) { f.what = 3; f.T = 3.0f; } }
    }
    // the kicking leg: s seconds since the kick (below 0: before it)
    static float swing(float s, float still, float backw, float kick) { if (s < -.42f || s > .62f) return still; if (s < -.12f) return mix(still, backw, ease((s + .42f) / .3f)); if (s < .02f) return mix(backw, kick, ease((s + .12f) / .14f)); return mix(kick, still, ease((s - .12f) / .5f)); }
    void football(float dt) {
        auto& f = fb; f.t += dt; if (f.t >= f.T) football_next(); const int a = f.has, b = a ^ 1; Pose q[2] = {rest(0, true), rest(1, true)}; const float u = f.t / f.T; float bx = 0, by = 0, size = 1; bool ball = true;
        auto leg = [&](int who, float s) { q[who].leg = who ? swing(s, 0, -16, 46) : swing(s, 52, 74, -6); float e = std::max(0.f, 1 - fabsf(s) * 3); q[who].arm += (who ? 14 : -10) * e; q[who].head += (who ? -4 : 4) * e; };
        const float ax = FOOT[a][0], ay = FOOT[a][1], ex = FOOT[b][0], ey = FOOT[b][1];
        auto fly = [&](float v, float tx, float ty, float up) { bx = mix(ax, tx, v) + f.bend * sinf(v * 3.14159f); by = mix(ay, ty, v) - up * 4 * v * (1 - v); };
        if (f.what == 0) { fly(u, ex, ey, a ? 60 : 110); leg(a, f.t); leg(b, f.t - f.T); f.spin += dt * 420 * (a ? -1 : 1); q[a].mood = a ? HAPPY : NEUTRAL; }
        else if (f.what == 1) { bx = ax + 5 * sinf(f.touches * 2.1f); by = ay - f.high * 4 * u * (1 - u); leg(a, u < .5f ? f.t : f.t - f.T); f.spin += dt * 200; q[a].mood = HAPPY; q[b].head += a ? 3 : -3; if (f.touches > 3) q[b].mood = b ? WORRIED : WORRIED; char s[24]; snprintf(s, sizeof s, "%d", f.touches + 1); c.text(int(ax) + (a ? -70 : 60), int(ay) - 60, s, 44, 0xFFFFE27A, true); }
        else if (f.what == 2) {   // goes past the other one
            const float v = f.t / 1.05f; if (v < 1.6f) { fly(std::min(v, 1.6f), b ? 40 : 430, b ? 1000 : 60, 50); if (v > 1) by += (b ? 1 : -1) * (v - 1) * 220; f.spin += dt * 700; } else { ball = f.t > 2.4f; bx = ax; by = mix(-40.f + (a ? 560 : 0), ay, std::min(1.f, (f.t - 2.4f) / .8f) * std::min(1.f, (f.t - 2.4f) / .8f)); }
            leg(a, f.t); leg(b, f.t - 1.05f); if (f.t > 1) { q[a].mood = HAPPY; jump(q[a], f.t); q[b].mood = f.t < 2.1f ? WORRIED : ANGRY; sulk(q[b], f.t); } if (f.t > 1 && f.t - dt <= 1) party(a ? 300 : 160, a ? 640 : 180);
        } else {   // lands on Garlico's head
            const float v = f.t / .8f; leg(a, f.t); if (v < 1) fly(v, 352, 566, 120); else { float w = (f.t - .8f), h = 1 - std::min(1.f, w / 1.1f); bx = mix(352, 146, std::min(1.f, w / 2.2f)); by = w < .5f ? 566 - 480 * w * (.5f - w) * 2 : mix(566, 868, ease((w - .5f) / 1.5f)) - 40 * h; q[1].squash *= 1 - .12f * std::max(0.f, 1 - w * 4); q[1].mood = w < 1.1f ? WORRIED : ANGRY; q[1].head += 9 * h * sinf(w * 22); q[0].mood = HAPPY; if (w > .3f) jump(q[0], w, 22); if (w < 1.2f) for (int i = 0; i < 3; i++) { float z = w * 5 + i * 2.1f; star(352 + 70 * cosf(z), 590 + 16 * sinf(z), 9); } } f.spin += dt * 300;
        }
        c.background(scene[1]); shadow(q[0].x, 520, 520 - q[0].y); labito(q[0]); shadow(q[1].x, 958, 958 - q[1].y); garlico(q[1]); (void)size;
        if (ball) sprite(part["ball"], bx, by, f.spin); confetti(dt); char s[48]; snprintf(s, sizeof s, "Labito %d : %d Garlico", f.goals[0], f.goals[1]); title(s);
    }
    void star(float x, float y, float r) { for (int i = 0; i < 5; i++) { float a = i * 72 * DEG; quad({x, y - 1, x + r * .35f * cosf(a + .6f), y + r * .35f * sinf(a + .6f), x + r * cosf(a), y + r * sinf(a), x + r * .35f * cosf(a - .6f), y + r * .35f * sinf(a - .6f)}, 0xFFFFE27A); } oval(x, y, r * .42f, r * .42f, 0, 0xFFFFE27A); }
    // ---- table tennis --------------------------------------------------------------------------------------------------------------------------
    struct { int from = 0, left = 5, pts[2]{}, won = -1; float t = 0, T = .75f, bx = 200, tx = 240, fx = 240, after = 0; bool out = false; } tt;
    void tennis(float dt) {
        auto& g = tt; Pose q[2] = {rest(0, false), rest(1, false)}; q[0].y = 505; q[0].x = 168; q[1].x = 300; q[1].y = 966; const float PY[2] = {372, 800}, PX[2] = {280, 188}; g.t += dt;
        const int a = g.from, b = a ^ 1; float x = 0, y = 0; const bool pause = g.after > 0;
        if (pause) { g.after -= dt; const int w = g.won; q[w].mood = HAPPY; jump(q[w], g.after, w ? 34 : 30); q[w ^ 1].mood = g.after > 1.2f ? WORRIED : ANGRY; sulk(q[w ^ 1], g.after); if (g.after <= 0) { if (g.pts[w] >= 5) g.pts[0] = g.pts[1] = 0; g.from = w; g.left = 3 + int(next() % 12); g.t = 0; g.T = .9f; g.out = false; g.fx = PX[w]; g.tx = PX[w ^ 1] + roll(-34, 34); g.bx = roll(130, 230); } }
        else if (g.t >= g.T) {
            if (g.out) { g.won = a; g.pts[a]++; g.after = 2.4f; party(a ? 300 : 170, a ? 620 : 150); if (g.pts[a] >= 5) { party(228, 480); g.after = 4; } }
            else { g.from = b; g.t = 0; g.T = roll(.52f, .82f); g.fx = g.tx; g.tx = PX[a] + roll(-34, 34); g.bx = roll(110, 250); g.out = --g.left <= 0; }
        }
        const int A = g.from, B = A ^ 1; const float u = std::min(1.f, g.t / g.T), Y0 = PY[A], Y1 = PY[B], by = A ? 540 : 668; 
        if (u < .58f) { float v = u / .58f; x = mix(g.fx, g.bx, v); y = mix(Y0, by, v) - 4 * v * (1 - v) * (A ? 74 : 34); } else { float v = (u - .58f) / .42f; x = mix(g.bx, g.tx, v); y = mix(by, Y1, v) - 4 * v * (1 - v) * (A ? 26 : 48); }
        if (g.out && !pause && u > .58f) x += (B ? -1 : 1) * (u - .58f) * 190;
        // the paddle follows the ball, and hits
        for (int i = 0; i < 2 && !pause; i++) { const float want = i == A ? g.fx : g.tx, off = want - PX[i], s = i == A ? g.t : g.t - g.T; const float hit = std::max(0.f, 1 - fabsf(s) * 6); q[i].x += off * .8f * (i == A ? 1 - ease(g.t / g.T) : ease(u * 1.3f)); (i ? q[i].arm : q[i].arm2) = (i ? 1 : -1) * (-6 + 34 * hit); q[i].head += (i ? -1 : 1) * 4 * hit; q[i].lean = (i ? -1 : 1) * 2.5f * hit; }
        c.background(scene[2]); shadow(q[0].x, 505); auto lb = labito(q[0]); auto pl = lb.at(53, 118); paddle(pl, q[0].arm2 + q[0].lean, 1); table();
        const bool ball = !pause; if (ball) glow(x, (u < .58f || !g.out) ? std::max(y + 4, by - 8 + (y > by ? y - by : 0)) : y, 12, 5, 0xFF000010, .5f);
        shadow(q[1].x, 966); auto gb = garlico(q[1]); auto pg = gb.at(-48, 10); paddle(pg, q[1].arm + q[1].lean, -1); if (ball) { oval(x, y, 9, 9, 0, 0xFFFFA033); oval(x - 2.5f, y - 3, 3, 2.4f, 0, 0xFFFFD9A8); }
        confetti(dt); char s[48]; snprintf(s, sizeof s, "Labito %d : %d Garlico", g.pts[0], g.pts[1]); title(s); if (pause && g.pts[g.won] >= 5) { std::string w = g.won ? "Garlico wins!" : "Labito wins!"; c.text((W - c.width(w, 50, true)) / 2, 556, w, 50, 0xFFFFE27A, true); }
    }
    void paddle(std::pair<float, float> p, float deg, int side) { const float a = deg * DEG, k = cosf(a), s = sinf(a); auto at = [&](float x, float y) { x *= side; return std::pair<float, float>{p.first + x * k - y * s, p.second + x * s + y * k}; }; auto h0 = at(44, 6), h1 = at(58, -20), o = at(70, -44); c.line(h0.first, h0.second, h1.first, h1.second, 10, 0xFFB98350); oval(o.first, o.second, 25, 29, deg + side * 24, 0xFF2A1418); oval(o.first, o.second, 23, 27, deg + side * 24, 0xFFE03A36); oval(o.first - 6, o.second - 9, 8, 11, deg + side * 24, 0x38FFFFFF); }
    void table() {
        quad({64, 470, 392, 470, 446, 716, 10, 716}, 0xFF1D62B8); quad({226, 470, 230, 470, 231, 716, 225, 716}, 0x90FFFFFF); c.line(64, 470, 392, 470, 4, 0xFFE8F1FF); c.line(64, 470, 10, 716, 5, 0xFFE8F1FF); c.line(392, 470, 446, 716, 5, 0xFFE8F1FF); quad({8, 714, 448, 714, 448, 732, 8, 732}, 0xFF123F7C); c.line(10, 716, 446, 716, 5, 0xFFE8F1FF);
        quad({34, 732, 52, 732, 50, 850, 38, 850}, 0xFF0C2145); quad({404, 732, 422, 732, 418, 850, 406, 850}, 0xFF0C2145);
        c.rect(32, 552, 392, 34, 0x40E6F0FF); for (int x = 32; x < 424; x += 9) c.rect(x, 552, 1, 34, 0x50FFFFFF); for (int y = 558; y < 586; y += 8) c.rect(32, y, 392, 1, 0x50FFFFFF); c.rect(30, 549, 396, 5, 0xFFF4F7FF);
    }
    // ---- the quieter ones --------------------------------------------------------------------------------------------------------------------------
    double since = 0, until = 0; int kind = CHAT, last = -1, talk = 0; float T() const { return float(now - since); }
    void dance(float dt) {
        const float beat = T() * 2.1f, b = fabsf(sinf(beat * 3.14159f)); Pose q[2] = {rest(0, false), rest(1, false)}; static constexpr uint32_t C[4] = {0xFFFF4FA0, 0xFF4FD6FF, 0xFFFFD23A, 0xFF7CFF6B};
        c.background(scene[0]); for (int i = 0; i < 4; i++) { float a = T() * (.7f + .2f * i) + i * 1.7f; glow(228 + 190 * sinf(a), (i & 1 ? 948 : 512) + 14 * cosf(a), 130, 46, C[(i + int(beat / 4)) & 3], .55f); }
        for (int i = 0; i < 2; i++) { const float w = sinf(beat * 1.5708f + i * 1.5708f); q[i].y -= 20 * b; q[i].squash = .955f + .06f * b; q[i].lean = 7 * w; q[i].head = -13 * w; q[i].arm = 26 * w; q[i].arm2 = -26 * w; q[i].x += 12 * w; q[i].mood = i ? HAPPY : int(beat / 8) % 3 == 1 ? NEUTRAL : HAPPY; }
        shadow(q[0].x, 520, 20 * b); labito(q[0]); shadow(q[1].x, 958, 20 * b); garlico(q[1]);
        for (int i = 0; i < 6; i++) { float t = fmodf(T() * .32f + i / 6.f, 1.f), x = (i & 1 ? 404 : 48) + 18 * sinf(t * 9 + i), y = 900 - t * 820; uint32_t a = uint32_t(230 * std::min(1.f, std::min(t, 1 - t) * 6)) << 24, col = a | (C[i & 3] & 0xFFFFFF); oval(x, y, 9, 6.5f, -20, col); c.line(x + 7, y - 2, x + 7, y - 34, 3, col); c.line(x + 7, y - 34, x + 20, y - 26, 4, col); }
        (void)dt;
    }
    void chat() {
        static const char* const S[][2] = {{"I had a bad idea.", "I am already in!"}, {"What could go wrong?", "I made a list."}, {"Trust me, I'm an atom.", "Atoms make up everything!"}, {"It runs on a PS4.", "Everything does now."}, {"Do you smell garlic?", "...rude."}, {"One more loop?", "Always one more loop."}, {"It compiled first try.", "Now I'm scared."}, {"Who left 1 GB free?", "Quick, a bigger model!"}, {"Is it a bug?", "It's a personality."}, {"I read the manual.", "Who ARE you?"}, {"We need more RAM.", "We need a snack."}, {"I'm feeling positive.", "You lost an electron?"}, {"Why is it warm here?", "That's the thinking."}, {"Can we fix it?", "We broke it first!"}, {"Is it done yet?", "Define done."}, {"Rematch after this?", "Bring tissues."}, {"I calculated the odds.", "And?"  }, {"My rings are in style.", "Three belts, no trousers."}, {"Ship it?", "On a Friday? Yes!"}, {"What's 9 billion numbers?", "A light lunch."}};
        const int n = int(sizeof S / sizeof *S); const float t = fmodf(T(), 8.5f); static float before = 0; if (t < before) talk = int(next() % uint32_t(n)); before = t; const auto& s = S[talk % n];
        Pose q[2] = {rest(0, false), rest(1, false)}; const bool one = t < 3.6f, two = t > 3.9f && t < 7.8f; if (one) { q[0].arm2 = -8 + 10 * sinf(t * 7) * (t < 2); q[0].head += 3 * sinf(t * 5); } if (two) { q[1].arm = 12 * sinf(t * 7) * (t < 6); q[1].head += 3 * sinf(t * 5); q[1].squash += .015f * sinf(t * 12) * (t < 6); if (talk % 5 == 4) q[1].mood = ANGRY; if (talk % 7 == 6) q[1].mood = WORRIED; } if (t > 5) q[0].mood = talk % 3 == 1 ? WORRIED : HAPPY;
        q[0].y = 560; q[1].y = 984; c.background(scene[0]); shadow(q[0].x, 560); labito(q[0]); shadow(q[1].x, 984); garlico(q[1]); if (one) bubble(s[0], 200, 22, 190, true, t); if (two) bubble(s[1], 160, 508, 250, true, t - 3.9f);
    }
    void idea(float dt) {   // the NickLabs way: a bulb, a bad idea, a bang
        const float t = T(); Pose q[2] = {rest(0, false), rest(1, false)}; q[0].y = 560; q[1].y = 984; const bool bang = t > 9.5f; float shake = bang && t < 10.4f ? 9 * (10.4f - t) * sinf(t * 70) : 0;
        if (t < 3) q[0].head = 6 * sinf(t * 1.6f); else if (!bang) { q[0].mood = HAPPY; q[0].arm2 = -28 + 5 * sinf(t * 9); if (t < 4) jump(q[0], t - 3, 26); if (t > 6.5f) jump(q[1], t, 20); } else { q[0].mood = t < 13 ? WORRIED : NEUTRAL; q[1].mood = WORRIED; if (t < 11) { q[0].lean = q[1].lean = shake * .5f; } if (t > 14.5f) q[1].mood = HAPPY; }
        q[0].x += shake; q[1].x -= shake; c.background(scene[0]); shadow(q[0].x, 560); labito(q[0]); shadow(q[1].x, 984); garlico(q[1]);
        if (t < 3) for (int i = 0; i < 3; i++) if (t > .5f + i * .6f) oval(300 + i * 30, 70, 8, 8, 0, 0xFFE8F1FF);
        if (t >= 3 && !bang) { float g = .7f + .3f * sinf(t * 9); glow(385, 70, 80, 80, 0xFFFFD84A, .55f * g); oval(385, 62, 24, 25, 0, 0xFFFFE27A); oval(377, 53, 7, 8, 0, 0xB0FFFFFF); c.panel(375, 84, 20, 17, 4, 0xFFB9C2D6); c.rect(375, 90, 20, 2, 0xFF7C88A3); }
        if (t > 4 && t < 6.4f) bubble("I have a terrible idea.", 170, 26, 170, true, t - 4); if (t > 6.5f && t < 9) bubble("Let's do it!", 215, 512, 250, true, t - 6.5f); if (t > 14.5f && t < 17.5f) bubble("Again?", 225, 512, 250, true, t - 14.5f); if (t > 12.f && t < 14.4f) bubble("Worth it.", 170, 26, 170, true, t - 12);
        if (bang && t < 9.75f) c.rect(0, 0, W, H, 0xE0FFFFFF); if (bang && t - dt <= 9.5f) party(228, 560);
        if (bang && t < 13) for (int i = 0; i < 16; i++) { float a = i * 2.4f, u = (t - 9.5f) / 3.5f, r = 60 + 200 * sqrtf(u); uint32_t al = uint32_t(170 * (1 - u)); glow(228 + r * cosf(a) * (.6f + (i % 3) * .2f), 540 + r * sinf(a) - 150 * u, 60 + 60 * u, 56 + 56 * u, al << 24 | (i & 1 ? 0x8A93A8 : 0x5B6478), 1); } confetti(dt);
    }
    void open_book(float x, float y, uint32_t cover, float t) { quad({x - 62, y - 32, x, y - 24, x, y + 40, x - 62, y + 32}, cover); quad({x, y - 24, x + 62, y - 32, x + 62, y + 32, x, y + 40}, cover); quad({x - 57, y - 38, x, y - 28, x, y + 33, x - 57, y + 25}, 0xFFF6F1E4); quad({x, y - 28, x + 57, y - 38, x + 57, y + 25, x, y + 33}, 0xFFEFE8D6); for (int i = 0; i < 4; i++) { float k = i * 12.f; c.line(x - 48, y - 24 + k, x - 9, y - 18 + k, 2, 0xFFA9A08C); c.line(x + 9, y - 18 + k, x + 48, y - 24 + k, 2, 0xFFA9A08C); }
        float f = fmodf(t, 4.f); if (f < .6f) { float p = 57 * cosf(f / .6f * 3.14159f), up = 26 * sinf(f / .6f * 3.14159f); if (p > 0) quad({x, y - 28, x + p, y - 36 - up, x + p, y + 26 - up, x, y + 33}, 0xFFFFFBEF); else quad({x + p, y - 36 - up, x, y - 28, x, y + 33, x + p, y + 26 - up}, 0xFFFFFBEF); } }
    void book(const Dash& d) {
        const float t = T(); Pose q[2] = {rest(0, false), rest(1, false)}; q[0].head = 4 * sinf(t * .8f); q[1].head = 4 * sinf(t * .7f + 1); const float gag = fmodf(t, 16.f); if (gag > 9 && gag < 12) q[1].mood = WORRIED; if (gag > 10 && gag < 13) q[0].mood = HAPPY; q[0].y = 560; q[1].y = 984; c.background(scene[0]); shadow(q[0].x, 560); labito(q[0]); auto a = Body{*this, q[0], 0, -273}.at(0, 168); open_book(a.first, a.second, 0xFF2E6FD0, t); shadow(q[1].x, 984); garlico(q[1]); auto b = Body{*this, q[1], 0, -160}.at(4, 62); open_book(b.first, b.second, 0xFFC23A3A, t + 1.7f);
        if (d.phase == 1 && d.prompt > 0) title("Page " + std::to_string(d.read / 500 + 1) + " of " + std::to_string(d.prompt / 500 + 1)); else if (gag > 9 && gag < 12) bubble("Plot twist!", 215, 512, 250, true, gag - 9);
    }
    void sleep() {
        const float t = T(), b = sinf(t * 1.3f); Pose q[2] = {rest(0, false), rest(1, false)}; for (int i = 0; i < 2; i++) { q[i].sleep = true; q[i].squash = .985f + .016f * (i ? sinf(t * 1.3f + 1) : b); q[i].head = (i ? -7.f : 8.f) + 2 * b; q[i].arm = i ? -55 : 0; q[i].arm2 = 50; } c.background(scene[3]); shadow(q[0].x, 520); labito(q[0]); shadow(q[1].x, 958); garlico(q[1]);
        for (int w = 0; w < 2; w++) for (int i = 0; i < 3; i++) { float u = fmodf(t * .28f + i / 3.f + w * .17f, 1.f); int s = 24 + int(26 * u); uint32_t a = uint32_t(230 * std::min(1.f, std::min(u, 1 - u) * 5)) << 24; c.text(int((w ? 372 : 286) + 60 * u + 8 * sinf(u * 9)), int((w ? 640 : 200) - 120 * u), "z", s, a | 0xCFE0FF, true); }
    }
    void trouble(const Dash& d, bool hot) {
        const float t = T(); Pose q[2] = {rest(0, false), rest(1, false)}; c.background(scene[0]); const float w = .5f + .5f * sinf(t * (hot ? 2 : 5)); c.rect(0, 0, W, H, hot ? uint32_t(50 + 50 * w) << 24 | 0xC85A10 : uint32_t(80 + 110 * w) << 24 | 0xB00814); q[0].mood = hot ? WORRIED : ANGRY; q[1].mood = hot || fmodf(t, 9.f) < 5 ? WORRIED : ANGRY; if (!hot) { q[0].y -= 9 * fabsf(sinf(t * 7)); q[0].arm2 = 20 * sinf(t * 7); q[1].x += 4 * sinf(t * 9); } else { q[0].arm2 = -30 + 26 * sinf(t * 11); q[1].arm = 20 * sinf(t * 11); q[0].squash = .97f + .01f * sinf(t * 5); }
        shadow(q[0].x, 520); labito(q[0]); shadow(q[1].x, 958); garlico(q[1]); if (hot) for (int i = 0; i < 6; i++) { float u = fmodf(t * .7f + i / 6.f, 1.f), x = i & 1 ? 180 + (i * 53) % 230 : 90 + (i * 37) % 150, y = (i & 1 ? 660 : 170) + 130 * u; oval(x, y, 5, 8, 0, uint32_t(230 * (1 - u)) << 24 | 0x7FD0FF); }
        title(hot ? std::to_string(d.soc_c) + " °C, that is hot" : "Something broke", hot ? 0xFFFFC45C : 0xFFFF8A8A);
    }
    // ---- backgrounds, choice, frame -------------------------------------------------------------------------------------------------------------------------
    static uint32_t rgb(float r, float g, float b) { auto k = [](float v) { return uint32_t(std::max(0.f, std::min(255.f, v))); }; return 0xFF000000u | k(r) << 16 | k(g) << 8 | k(b); }
    void paint() {
        for (int s = 0; s < 4; s++) {
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { float v = float(y) / H, u = (x - W / 2.f) / W, k = std::max(0.f, 1 - 1.6f * (u * u + (v - .5f) * (v - .5f))), n = roll(-1.2f, 1.2f);
                if (s == 1) { float d = (y - 330) / 680.f; if (y < 330) c.px[size_t(y) * W + x] = rgb(9 + 18 * v + n, 20 + 50 * v + n, 52 + 90 * v + n); else { bool z = int(powf(d, .72f) * 9) & 1; float l = .72f + .34f * d - .5f * u * u; c.px[size_t(y) * W + x] = rgb((z ? 34 : 42) * l + n, (z ? 118 : 134) * l + n, (z ? 58 : 66) * l + n); } }
                else if (s == 2) { if (y < 400) c.px[size_t(y) * W + x] = rgb(30 + 30 * k + n, 40 + 36 * k + n, 78 + 50 * k + n); else { float d = (y - 400) / 612.f; c.px[size_t(y) * W + x] = rgb(126 + 40 * d + 8 * sinf(x * .02f + y * .3f) + n, 62 + 26 * d + 4 * sinf(x * .02f + y * .3f) + n, 50 + 16 * d + n); } }
                else if (s == 3) c.px[size_t(y) * W + x] = rgb(6 + 12 * v + n, 9 + 16 * v + n, 30 + 36 * v + n);
                else c.px[size_t(y) * W + x] = rgb(9 + 22 * k + n, 22 + 56 * k + n, 56 + 108 * k + n); }
            if (s == 0) { glow(200, 560, 250, 52, 0xFF4F9CFF, .28f); glow(250, 975, 250, 52, 0xFF4F9CFF, .28f); }
            if (s == 1) { for (int i = 0; i < 260; i++) oval(roll(0, W), roll(196, 322), 4, 5, 0, 0x60000000 | (next() & 0x7F7F7F) + 0x202030); c.rect(0, 318, W, 14, 0xFFE8EEF6); c.rect(0, 326, W, 6, 0xFF1C4FA0); for (int i = 0; i < 2; i++) { float x = i ? 400 : 56; c.line(x, 60, x, 200, 6, 0xFF30415F); glow(x, 74, 100, 80, 0xFFEAF3FF, .7f); c.panel(int(x) - 34, 58, 68, 26, 6, 0xFFF6FAFF); } c.line(0, 690, W, 690, 5, 0x90FFFFFF); for (int i = 0; i < 72; i++) { float a = i * 5 * DEG, b = a + 5 * DEG; c.line(228 + 150 * cosf(a), 690 + 72 * sinf(a), 228 + 150 * cosf(b), 690 + 72 * sinf(b), 4, 0x90FFFFFF); } }
            if (s == 2) { c.rect(0, 392, W, 10, 0xFF1A2440); for (int i = 0; i < 3; i++) glow(76 + i * 152, 20, 110, 200, 0xFFCFE2FF, .22f); }
            if (s == 3) { for (int i = 0; i < 90; i++) { float r = roll(.8f, 2.2f); oval(roll(0, W), roll(0, 640), r, r, 0, 0xA0E8F0FF); } glow(392, 92, 100, 100, 0xFFFFF2C8, .25f); oval(392, 92, 36, 36, 0, 0xFFFFF2C8); oval(377, 84, 32, 32, 0, rgb(8, 11, 34)); glow(228, 980, 330, 150, 0xFF27457C, .5f); }
            scene[s].w = W; scene[s].h = H; scene[s].px = c.px;
        }
    }
    void load(const Pack& p, uint32_t seed) {
        rnd = seed ? seed : 1; const uint8_t* d; size_t n; if (p.find("regular.ttf", d, n)) c.regular.open(d, n); if (p.find("semibold.ttf", d, n)) c.bold.open(d, n);
        std::string t = p.text("rig.txt"); size_t at = 0; const char* M[4] = {"neutral", "happy", "worried", "angry"}; int seen = 0;
        while (at < t.size()) { size_t e = t.find('\n', at); if (e == t.npos) e = t.size(); char name[24]; float x, y; if (std::sscanf(t.substr(at, e - at).c_str(), "%23s %f %f", name, &x, &y) == 3) {
            if (name[0] == 'h' && name[1] == '-') { Part (&s)[4][16] = name[2] == 'b' ? back : name[2] == 'f' ? front : shut; for (int m = 0; m < 4; m++) for (int i = 0; i < 16; i++) { char f[24]; std::snprintf(f, sizeof f, "%c-%s-%02d", name[2], M[m], i); seen += p.sprite(f, s[m][i].m); premultiply(s[m][i].m); s[m][i].px = x; s[m][i].py = y; } }
            else { Part& q = part[name]; seen += p.sprite(name, q.m); premultiply(q.m); q.px = x; q.py = y; } } at = e + 1; }
        ok = seen == 192 + 22; paint(); football_next();
    }
    void choose(const Dash& d) {
        static constexpr float P[4][SLEEP + 1] = {{3, 3, 2, 2.4f, 1.4f, .6f, 1.4f}, {1.4f, 1.4f, .8f, 1, .7f, 3.4f, .2f}, {2, 2, 1, 2.2f, 2.4f, .6f, .1f}, {3, 3, 2.2f, 1.6f, 1, .3f, 0}};
        const float* w = P[d.phase & 3]; float all = 0; for (int i = 0; i <= SLEEP; i++) if (i != last) all += w[i]; float r = roll(0, all); int k = CHAT; for (int i = 0; i <= SLEEP; i++) if (i != last) { r -= w[i]; if (r <= 0) { k = i; break; } }
        begin(k);
    }
    void begin(int k) { static constexpr float L[KINDS] = {48, 50, 24, 25.5f, 18.5f, 30, 32, 8, 8}; last = kind = k; since = now; until = now + L[k] * (k == CHAT || k == IDEA ? 1 : roll(.8f, 1.3f)); talk = int(next() % 1000); bits.clear(); if (k == TENNIS) { tt = {}; tt.left = 6; } if (k == FOOTBALL) { fb = {}; fb.has = int(next() & 1); football_next(); } }
    void draw(const Dash& d, double t, int state) {   // state: mood() of the dashboard, 2 = hot, 3 = a problem
        const float dt = std::max(0.f, std::min(.1f, float(t - now))); now = t; const int must = state == 3 ? ALARM : state == 2 ? HOT : -1;
        if (must >= 0 ? kind != must : (now >= until || kind == HOT || kind == ALARM || last < 0)) { if (must >= 0) begin(must); else choose(d); }
        turn = fmodf(turn + dt * (kind == SLEEP ? 3.f : kind == DANCE ? 16.f : kind == ALARM ? 20.f : 10.f), 16.f);
        switch (kind) { case FOOTBALL: football(dt); break; case TENNIS: tennis(dt); break; case DANCE: dance(dt); break; case CHAT: chat(); break; case IDEA: idea(dt); break; case BOOK: book(d); break; case SLEEP: sleep(); break; default: trouble(d, kind == HOT); }
        const float in = float(now - since) * 2.5f; if (in < 1) c.rect(0, 0, W, H, uint32_t(255 * (1 - in)) << 24 | 0x050C22);
    }
    // into the big picture (or directly into the screen's memory), with round corners; under: the picture behind the corners
    void show(uint32_t* to, int stride, int x, int y, const Canvas& under) const {
        constexpr int R = 18; for (int j = 0; j < H; j++) { uint32_t* d = to + size_t(y + j) * stride + x; std::memcpy(d, &c.px[size_t(j) * W], W * 4); if (j >= R && j < H - R) continue; const float dy = j < R ? R - j - .5f : j - (H - R) + .5f;
            for (int i = 0; i < R; i++) { float dx = R - i - .5f, o = sqrtf(dx * dx + dy * dy) - R + .5f; if (o <= 0) continue; const uint32_t a = uint32_t(256 * std::min(1.f, o)); for (int s : {i, W - 1 - i}) { uint32_t A = under.px[size_t(y + j) * under.w + x + s], B = c.px[size_t(j) * W + s]; d[s] = 0xFF000000u | (((A & 0xFF00FF) * a + (B & 0xFF00FF) * (256 - a)) >> 8 & 0xFF00FF) | (((A & 0xFF00) * a + (B & 0xFF00) * (256 - a)) >> 8 & 0xFF00); } } }
    }
};
