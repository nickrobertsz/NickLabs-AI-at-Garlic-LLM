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
#include "nplay.hpp"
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
    Image back; Phrases phrases; Play play; Canvas under{1920, 1080};   // under: the background behind the figures' corners
    void load(const Pack& p, Canvas& c, uint32_t seed = 0) {
        const uint8_t* d; size_t n; if (!seed) seed = uint32_t(std::random_device{}());
        if (p.find("regular.ttf", d, n)) c.regular.open(d, n);
        if (p.find("semibold.ttf", d, n)) c.bold.open(d, n);
        p.image("back.jpg", back); under.background(back); play.load(p, seed);
        std::string t = p.text("thinking.txt"), l; std::vector<std::string> all;
        for (char ch : t + "\n") if (ch == '\n') { if (!l.empty()) all.push_back(l); l.clear(); } else if (ch != '\r') l += ch;
        std::sort(all.begin(), all.end()); all.erase(std::unique(all.begin(), all.end()), all.end());   // a phrase twice in the file counts once
        phrases.set(all, seed);
    }
};
constexpr int PLAY_X = 1424, PLAY_Y = 28;   // the right quarter belongs to the figures
inline void draw_panels(Canvas& c, const Dash& d, Art& a) {   // everything but the figures
    c.background(a.back);
    draw_header(c, d, 40, 28, 1360, 84);
    draw_activity(c, d, a.phrases.current(d.now, d.phase == 2), 40, 136, 1360, 300);
    draw_numbers(c, d, 40, 460, 1360, 210);
    draw_speed(c, d, 40, 694, 670, 346);
    draw_log(c, d, 730, 694, 670, 346);
}
inline void draw_dashboard(Canvas& c, const Dash& d, Art& a) { draw_panels(c, d, a); a.play.draw(d, d.now, mood(d)); a.play.show(c.px.data(), c.w, PLAY_X, PLAY_Y, a.under); }
