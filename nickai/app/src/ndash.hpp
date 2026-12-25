// SPDX-License-Identifier: GPL-3.0-or-later
// The dashboard on the TV: the frame; the panels are in dash/*.inc.
#pragma once
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_NO_SIMD
#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_STATIC
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#include "nscreen.hpp"
#pragma clang diagnostic pop
#include "ndashdata.hpp"
#include <memory>
#include <random>
// colours, 0xAARRGGBB
constexpr uint32_t PANEL = 0xB00A1838u, LINE = 0xFF27457Cu, WHITE = 0xFFF2F6FFu, SOFT = 0xFF9DB2DAu, BLUE = 0xFF4FB4FFu, GREEN = 0xFF5FE0A0u, AMBER = 0xFFFFC45Cu, RED = 0xFFFF6B6Bu, TRACK = 0xFF1B2F5Cu;
#include "../dash/text.inc"
#include "../dash/phrases.inc"
#include "../dash/header.inc"
#include "../dash/activity.inc"
#include "../dash/numbers.inc"
#include "../dash/speed.inc"
#include "../dash/log.inc"
#include "../dash/mood.inc"
struct Art {
    Image back, garlico, face[4][16], blink[4]; Phrases phrases; double blink_at = 4;
    void load(const Pack& p, Canvas& c) {
        const char* m[4] = {"neutral", "happy", "worried", "angry"}; const uint8_t* d; size_t n;
        if (p.find("regular.ttf", d, n)) c.regular.open(d, n);
        if (p.find("semibold.ttf", d, n)) c.bold.open(d, n);
        p.image("back.jpg", back); p.image("garlico.png", garlico);
        for (int i = 0; i < 4; i++) { for (int k = 0; k < 16; k++) { char s[24]; snprintf(s, sizeof s, "%s-%02d", m[i], k); p.sprite(s, face[i][k]); } p.sprite(std::string(m[i]) + "-blink", blink[i]); }
        std::string t = p.text("thinking.txt"), l; std::vector<std::string> all;
        for (char ch : t + "\n") if (ch == '\n') { if (!l.empty()) all.push_back(l); l.clear(); } else if (ch != '\r') l += ch;
        std::sort(all.begin(), all.end()); all.erase(std::unique(all.begin(), all.end()), all.end());   // a phrase twice in the file counts once
        phrases.set(all, uint32_t(std::random_device{}()));
    }
};
inline void draw_dashboard(Canvas& c, const Dash& d, Art& a) {
    c.background(a.back);
    draw_header(c, d, 40, 28, 1840, 84);
    draw_activity(c, d, a.phrases.current(d.now, d.phase == 2), 40, 136, 1360, 300);
    draw_numbers(c, d, 40, 460, 1360, 210);
    draw_speed(c, d, 40, 694, 670, 346);
    draw_log(c, d, 730, 694, 670, 346);
    const int m = std::max(0, std::min(3, mood(d))); const double step = d.phase == 0 ? 6 : 12;   // turns slower when idle
    const int f = int(d.now * step) & 15; if (d.now > a.blink_at + .16) a.blink_at = d.now + 3 + std::fmod(d.now * 7.3, 4.0);
    const Image& face = d.now >= a.blink_at && a.blink[m].w ? a.blink[m] : a.face[m][f];
    c.image(face, 1660 - face.w / 2, 150); c.image(a.garlico, 1890 - a.garlico.w, 1040 - a.garlico.h);
}
