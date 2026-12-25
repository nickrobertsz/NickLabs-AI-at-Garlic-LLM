// SPDX-License-Identifier: GPL-3.0-or-later
// The canvas of the on-screen dashboard: shapes, text, pictures. No system calls here, so the same code draws a PNG on a PC.
#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "stb/stb_image.h"
#include "stb/stb_truetype.h"

struct Image { int w = 0, h = 0; std::vector<uint32_t> px; };   // 0xAARRGGBB

struct Font {   // one weight; glyphs are drawn once per size and kept
    struct Glyph { int w = 0, h = 0, x = 0, y = 0; float step = 0; std::vector<uint8_t> a; };
    stbtt_fontinfo info{}; bool ok = false; std::map<uint32_t, Glyph> kept;
    void open(const uint8_t* d, size_t n) { ok = n > 100 && stbtt_InitFont(&info, d, stbtt_GetFontOffsetForIndex(d, 0)); }
    const Glyph& get(uint32_t c, int size) {
        auto it = kept.find(c | uint32_t(size) << 21); if (it != kept.end()) return it->second;
        Glyph g; if (ok) {
            float s = stbtt_ScaleForPixelHeight(&info, float(size)); int adv = 0, l = 0;
            stbtt_GetCodepointHMetrics(&info, int(c), &adv, &l); g.step = adv * s;
            uint8_t* b = stbtt_GetCodepointBitmap(&info, 0, s, int(c), &g.w, &g.h, &g.x, &g.y);
            if (b) { g.a.assign(b, b + g.w * g.h); stbtt_FreeBitmap(b, nullptr); }
        }
        return kept[c | uint32_t(size) << 21] = std::move(g);
    }
    int ascent(int size) { if (!ok) return size; int a, d, l; stbtt_GetFontVMetrics(&info, &a, &d, &l); return int(a * stbtt_ScaleForPixelHeight(&info, float(size))); }
};

struct Canvas {
    int w, h; std::vector<uint32_t> px; Font regular, bold; std::vector<std::string>* said = nullptr;   // tests: the texts drawn
    struct Mark { int x, y, w, size; std::string s; }; std::vector<Mark>* marks = nullptr; std::vector<std::array<float, 4>>* lines = nullptr;   // tests: where
    Canvas(int W, int H) : w(W), h(H), px(size_t(W) * H, 0xFF000000u) {}
    void blend(int x, int y, uint32_t c, int a) {   // a: 0..255, on top of the colour's own alpha
        if (x < 0 || y < 0 || x >= w || y >= h) return;
        a = a * int(c >> 24) / 255; if (a <= 0) return;
        uint32_t& d = px[size_t(y) * w + x]; if (a >= 255) { d = c | 0xFF000000u; return; }
        uint32_t rb = d & 0xFF00FF, g = d & 0xFF00; const uint32_t k = uint32_t(a) + (a >> 7);
        rb += (((c & 0xFF00FF) - rb) * k) >> 8; g += (((c & 0xFF00) - g) * k) >> 8;
        d = 0xFF000000u | (rb & 0xFF00FF) | (g & 0xFF00);
    }
    // filled rectangle
    void rect(int x, int y, int rw, int rh, uint32_t c) { for (int j = std::max(0, y); j < std::min(h, y + rh); j++) for (int i = std::max(0, x); i < std::min(w, x + rw); i++) blend(i, j, c, 255); }
    // filled rectangle with round corners of radius r
    void panel(int x, int y, int rw, int rh, int r, uint32_t c) {
        r = std::max(0, std::min(r, std::min(rw, rh) / 2));
        for (int j = 0; j < rh; j++) for (int i = 0; i < rw; i++) {
            float dx = i < r ? r - i - .5f : i >= rw - r ? i - (rw - r) + .5f : 0, dy = j < r ? r - j - .5f : j >= rh - r ? j - (rh - r) + .5f : 0;
            int a = 255; if (dx > 0 && dy > 0) a = int(255 * std::max(0.f, std::min(1.f, r - sqrtf(dx * dx + dy * dy) + .5f)));
            blend(x + i, y + j, c, a);
        }
    }
    // horizontal progress bar, part = 0..1
    void bar(int x, int y, int bw, int bh, double part, uint32_t c, uint32_t back) {
        part = std::isfinite(part) ? std::max(0., std::min(1., part)) : 0; panel(x, y, bw, bh, bh / 2, back);
        int f = int(bw * part + .5); if (f > 0) panel(x, y, std::max(f, std::min(bh, bw)), bh, bh / 2, c);
    }
    // line of the given thickness
    void line(float x0, float y0, float x1, float y1, float t, uint32_t c) {
        if (lines) lines->push_back({x0, y0, x1, y1});
        float dx = x1 - x0, dy = y1 - y0, L = dx * dx + dy * dy;
        for (int y = int(std::min(y0, y1) - t) - 1; y <= int(std::max(y0, y1) + t) + 1; y++) for (int x = int(std::min(x0, x1) - t) - 1; x <= int(std::max(x0, x1) + t) + 1; x++) {
            float u = L > 0 ? std::max(0.f, std::min(1.f, ((x - x0) * dx + (y - y0) * dy) / L)) : 0, ex = x - x0 - u * dx, ey = y - y0 - u * dy;
            blend(x, y, c, int(255 * std::max(0.f, std::min(1.f, t / 2 + .5f - sqrtf(ex * ex + ey * ey)))));
        }
    }
    static uint32_t next(const std::string& s, size_t& i) {   // one UTF-8 character; broken bytes become '?'
        uint8_t c = uint8_t(s[i++]); if (c < 0x80) return c;
        int n = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0; if (!n || i + n > s.size()) return '?';
        uint32_t v = c & (0x3F >> n); for (int k = 0; k < n; k++) { if ((uint8_t(s[i]) & 0xC0) != 0x80) return '?'; v = v << 6 | (uint8_t(s[i++]) & 0x3F); }
        return v;
    }
    // width in pixels of a text
    int width(const std::string& s, int size, bool b = false) { float t = 0; for (size_t i = 0; i < s.size();) t += (b ? bold : regular).get(next(s, i), size).step; return int(t + .5f); }
    // text; (x, y) is its top left corner. Returns the width.
    int text(int x, int y, const std::string& s, int size, uint32_t c, bool b = false) {
        if (said) said->push_back(s);
        if (marks) marks->push_back({x, y, width(s, size, b), size, s});
        Font& f = b ? bold : regular; float at = float(x); int base = y + f.ascent(size);
        for (size_t i = 0; i < s.size();) {
            const auto& g = f.get(next(s, i), size); int gx = int(at + .5f) + g.x, gy = base + g.y;
            for (int v = 0; v < g.h; v++) for (int u = 0; u < g.w; u++) if (g.a[size_t(v) * g.w + u]) blend(gx + u, gy + v, c, g.a[size_t(v) * g.w + u]);
            at += g.step;
        }
        return int(at + .5f) - x;
    }
    // text cut with "..." when it is wider than max pixels
    int text_fit(int x, int y, std::string s, int size, uint32_t c, int max, bool b = false) {
        if (width(s, size, b) > max) { while (!s.empty() && width(s + "...", size, b) > max) { while (s.size() > 1 && (uint8_t(s.back()) & 0xC0) == 0x80) s.pop_back(); s.pop_back(); } s += "..."; }
        return text(x, y, s, size, c, b);
    }
    void image(const Image& m, int x, int y) { for (int j = 0; j < m.h; j++) for (int i = 0; i < m.w; i++) { uint32_t c = m.px[size_t(j) * m.w + i]; if (c >> 24) blend(x + i, y + j, c, 255); } }
    void background(const Image& m) { if (m.w == w && m.h == h) std::memcpy(px.data(), m.px.data(), px.size() * 4); else std::fill(px.begin(), px.end(), 0xFF050C22u); }
};

inline bool decode(const uint8_t* d, size_t n, Image& m) {
    int w, h, c; uint8_t* p = stbi_load_from_memory(d, int(n), &w, &h, &c, 4); if (!p) return false;
    m.w = w; m.h = h; m.px.resize(size_t(w) * h);
    for (size_t i = 0; i < m.px.size(); i++) m.px[i] = uint32_t(p[i * 4 + 3]) << 24 | uint32_t(p[i * 4]) << 16 | uint32_t(p[i * 4 + 1]) << 8 | p[i * 4 + 2];
    stbi_image_free(p); return true;
}
// dash.pak: "NLPK", count, then per file name[24], offset, length; built by tools/dash_pack.py and linked into the program
struct Pack {
    const uint8_t* d; size_t n;
    bool find(const std::string& name, const uint8_t*& p, size_t& len) const {
        uint32_t k; if (n < 8 || std::memcmp(d, "NLPK", 4)) return false; std::memcpy(&k, d + 4, 4);
        for (uint32_t i = 0; i < k && 8 + (i + 1) * 32ull <= n; i++) { const uint8_t* e = d + 8 + i * 32; uint32_t o, l; std::memcpy(&o, e + 24, 4); std::memcpy(&l, e + 28, 4);
            if (!std::strncmp((const char*)e, name.c_str(), 24) && uint64_t(o) + l <= n) { p = d + o; len = l; return true; } }
        return false;
    }
    std::string text(const std::string& name) const { const uint8_t* p; size_t l; return find(name, p, l) ? std::string((const char*)p, l) : ""; }
    // name.jpg holds the colours, name.a the transparency (in its red channel)
    bool sprite(const std::string& name, Image& m) const { Image a; if (!image(name + ".jpg", m) || !image(name + ".a", a) || a.px.size() != m.px.size()) { m = {}; return false; }
        for (size_t i = 0; i < m.px.size(); i++) m.px[i] = (m.px[i] & 0xFFFFFF) | (a.px[i] & 0xFF0000) << 8; return true; }
    bool image(const std::string& name, Image& m) const { const uint8_t* p; size_t l; return find(name, p, l) && decode(p, l, m); }
};
