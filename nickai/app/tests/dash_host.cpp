// SPDX-License-Identifier: GPL-3.0-or-later
// Draws and checks the dashboard on a PC: dash_host PACK check PART | dash_host PACK png OUT_DIR | dash_host PACK play OUT_DIR
#include "ndash.hpp"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#include "stb/stb_image_write.h"
#pragma clang diagnostic pop
#include <cstdio>
#include <functional>
#include <set>
#include <chrono>
static int bad = 0;
#define FAIL(...) do { if (++bad <= 6) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)
static std::vector<std::pair<std::string, Dash>> scenes() {
    std::vector<std::pair<std::string, Dash>> v; Dash d;
    d.now = 83; d.build = "c10-dash1"; d.version = "0.9.0"; d.address = "192.168.1.20:11434"; d.free_ram_mib = 379; d.gpu_total_mib = 4608; v.push_back({"empty", d});
    d.model = "dory2-4b-garlic"; d.context = 176512; d.loops = 2; d.gpu_mib = 4448; d.soc_c = 64; d.cpu_c = 58; d.requests = 1234; d.tokens_in = 265911; d.tokens_out = 48213; d.now = 11237; d.phase_s = 62;
    d.log = {"23:41:02 INFO model ready: dory2-4b-garlic ctx_limit=176512 gpu_reserved_mib=4448 load_s=72.08 flex_free_mib=379", "23:41:09 INFO request 12 done", "23:41:30 WARN http: client closed the connection"}; v.push_back({"idle", d});
    for (int i = 0; i < 120; i++) d.speeds.push_back(i < 30 ? 0 : i < 60 ? 71 + 9 * std::sin(i * .4f) : 30 + 2 * std::sin(i * .7f));
    d.phase = 1; d.prompt = 120704; d.cached = 4096; d.read = 40352; d.phase_s = 754; d.request_s = 754; d.speed = 58.4; d.context_used = 40352; d.active = 1; d.queued = 2; d.agent = "claude"; v.push_back({"reading", d});
    d.phase = 2; d.read = d.prompt; d.written = d.thought = 812; d.phase_s = 27; d.request_s = 5122; d.speed = 30.2; d.context_used = 121516; v.push_back({"thinking", d});
    d.phase = 3; d.written = 2317; d.thought = 2048; d.phase_s = 9; d.speed = 31.7; d.context_used = 123021; v.push_back({"writing", d});
    d.phase = 0; d.speed = 0; d.errors = 3; d.problem = "The graphics chip stopped answering: GPU command did not complete within 30 seconds, at token 4120 of the prompt"; d.log.assign(8, "23:59:59 ERROR a very long line that must be cut before it leaves the panel on the right side of the screen, whatever happens"); v.push_back({"problem", d});
    return v;
}
static bool any(const std::vector<std::string>& v, const std::string& s) { for (auto& x : v) if (x.find(s) != std::string::npos) return true; return false; }
static std::string join(const std::vector<std::string>& v) { std::string r; for (auto& x : v) r += (r.empty() ? "" : " | ") + x; return r; }
static Art art; static Canvas canvas(1920, 1080); static std::vector<Canvas::Mark> marks; static std::vector<std::array<float, 4>> lines;
// draws one panel on a clean picture; everything outside its box must stay as it was
static std::vector<std::string> panel(const char* scene, int x, int y, int w, int h, const std::function<void()>& f, int min_px = 2000) {
    std::vector<std::string> said; std::fill(canvas.px.begin(), canvas.px.end(), 0xFF010203u); marks.clear(); lines.clear(); canvas.said = &said; canvas.marks = &marks; canvas.lines = &lines; f(); canvas.said = nullptr; canvas.marks = nullptr; canvas.lines = nullptr; int in = 0, out = 0, ox = 0, oy = 0;
    for (int j = 0; j < 1080; j++) for (int i = 0; i < 1920; i++) if (canvas.px[size_t(j) * 1920 + i] != 0xFF010203u) { if (i >= x && i < x + w && j >= y && j < y + h) in++; else { if (!out++) { ox = i; oy = j; } } }
    if (out) FAIL("scene %s: %d pixels drawn outside the box x=%d y=%d w=%d h=%d, the first at (%d, %d)", scene, out, x, y, w, h, ox, oy);
    if (in < min_px) FAIL("scene %s: almost nothing was drawn (%d pixels)", scene, in);
    for (size_t i = 0; i < marks.size(); i++) { auto& a = marks[i]; if (a.s.empty()) continue;
        if (a.y + a.size > y + h) FAIL("scene %s: the text \"%s\" (size %d at y=%d) goes below the box, which ends at y=%d", scene, a.s.substr(0, 40).c_str(), a.size, a.y, y + h);
        for (size_t k = i + 1; k < marks.size(); k++) { auto& b = marks[k]; if (!b.s.empty() && a.x < b.x + b.w && b.x < a.x + a.w && a.y + a.size * .15 < b.y + b.size * .85 && b.y + b.size * .15 < a.y + a.size * .85)
            FAIL("scene %s: the text \"%s\" (x=%d to %d, y=%d, size %d) and the text \"%s\" (x=%d to %d, y=%d, size %d) are drawn over each other", scene, a.s.substr(0, 40).c_str(), a.x, a.x + a.w, a.y, a.size, b.s.substr(0, 40).c_str(), b.x, b.x + b.w, b.y, b.size); } }
    return said;
}
// the curve of the speed panel: where its points are for known values
static void curve() {
    const int L = 64, R = 686, T = 766, B = 1012; Dash d;
    auto draw = [&](const char* what, std::vector<float> v) { d.speeds = std::move(v); panel(what, 40, 694, 670, 346, [&] { draw_speed(canvas, d, 40, 694, 670, 346); }); std::vector<std::pair<float, float>> p; for (auto& l : lines) { p.push_back({l[0], l[1]}); p.push_back({l[2], l[3]}); } std::sort(p.begin(), p.end()); return p; };
    auto at = [&](const char* what, std::pair<float, float> p, float x, float y) { if (std::fabs(p.first - x) > 4 || std::fabs(p.second - y) > 4) FAIL("%s is drawn at (%.0f, %.0f), it must be at (%.0f, %.0f)", what, p.first, p.second, x, y); };
    std::vector<float> up; for (int i = 0; i < 120; i++) up.push_back(i * .5f);
    auto p = draw("rising", up); if (p.size() < 200) { FAIL("d.speeds has 120 values: only %zu lines of the curve were drawn", p.size() / 2); return; }
    at("d.speeds rises from 0 to 59.5: the oldest value (d.speeds.front(), 0)", p.front(), L, B); at("d.speeds rises from 0 to 59.5: the newest value (d.speeds.back(), 59.5, the highest)", p.back(), R, T); at("d.speeds rises from 0 to 59.5: the value in the middle (29.75)", p[p.size() / 2], L + (R - L) / 2.f, (T + B) / 2.f);
    p = draw("few values", std::vector<float>(30, 5.f)); if (p.size() < 50) FAIL("d.speeds has 30 values: only %zu lines were drawn", p.size() / 2); else { at("30 values of 5.0 (the scale is at least 10): the oldest", p.front(), L + (R - L) * 90 / 119.f, (T + B) / 2.f); at("30 values of 5.0 (the scale is at least 10): the newest", p.back(), R, (T + B) / 2.f); }
    for (int n = 0; n < 2; n++) { p = draw(n ? "one value" : "no values", std::vector<float>(n, 20.f)); if (!p.empty()) FAIL("d.speeds has %d values: no curve must be drawn", n); int k = 0; for (int y : {T, (T + B) / 2, B}) { bool hit = false; for (int o = -2; o <= 2; o++) hit |= canvas.px[size_t(y + o) * 1920 + 300] != canvas.px[size_t(y + 12 > B ? y - 12 : y + 12) * 1920 + 300]; k += hit; } if (k != 3) FAIL("d.speeds has %d values: only %d of the three thin horizontal lines are there (they are always drawn)", n, k); }
}
static void order() {
    Dash d; for (int i = 1; i <= 12; i++) d.log.push_back("line number " + std::to_string(i)); panel("log of 12 lines", 730, 694, 670, 346, [&] { draw_log(canvas, d, 730, 694, 670, 346); }); std::vector<Canvas::Mark> m; for (auto& a : marks) if (a.s.find("line number") == 0) m.push_back(a);
    std::stable_sort(m.begin(), m.end(), [](auto& a, auto& b) { return a.y < b.y; }); std::string got, want; for (auto& a : m) got += a.s.substr(12) + " "; for (int i = 5; i <= 12; i++) want += std::to_string(i) + " ";
    if (got != want) FAIL("a log with the lines 1 to 12 (12 is the newest, d.log.back()) shows from top to bottom: %s- it must show: %s", got.c_str(), want.c_str());
}
#define NEED(s) do { if (!any(t, s)) FAIL("scene %s: the text \"%s\" is missing. Drawn: %s", n.c_str(), std::string(s).c_str(), join(t).substr(0, 300).c_str()); } while (0)
#define NOT(s) do { if (any(t, s)) FAIL("scene %s: the text \"%s\" must not appear. Drawn: %s", n.c_str(), std::string(s).c_str(), join(t).substr(0, 300).c_str()); } while (0)
static void eq(const char* call, const std::string& a, const std::string& b) { if (a != b) FAIL("%s returned \"%s\", expected \"%s\"", call, a.c_str(), b.c_str()); }
static void check(const std::string& p) {
    if (p == "text") {
        eq("number(0)", number(0), "0"); eq("number(999)", number(999), "999"); eq("number(1000)", number(1000), "1,000"); eq("number(176512)", number(176512), "176,512"); eq("number(1002003)", number(1002003), "1,002,003");
        eq("duration(0)", duration(0), "0 s"); eq("duration(7.9)", duration(7.9), "7 s"); eq("duration(59.99)", duration(59.99), "59 s"); eq("duration(65)", duration(65), "1 min 05 s"); eq("duration(3599)", duration(3599), "59 min 59 s"); eq("duration(3600)", duration(3600), "1 h 00 min"); eq("duration(11237)", duration(11237), "3 h 07 min"); eq("duration(90061)", duration(90061), "1 d 1 h"); eq("duration(-3)", duration(-3), "0 s");
    }
    if (p == "phrases") {
        std::vector<std::string> all; for (int i = 0; i < 40; i++) all.push_back("P" + std::to_string(i)); std::string first[2];
        for (int run = 0; run < 2; run++) {
            Phrases f; f.set(all, 77 + run); eq("current() while not thinking", f.current(1, false), ""); std::vector<std::string> seen; double since = 0;
            for (double t = 10; t < 10 + 40 * 5 * 3; t += .1) { std::string s = f.current(t, true); if (s.empty()) { FAIL("current() returned an empty text while thinking"); return; }
                if (seen.empty() || seen.back() != s) { if (seen.size() > 1 && (t - since < 2.8 || t - since > 5.3)) { FAIL("a phrase stayed %.1f s, wanted 3 to 5", t - since); return; } seen.push_back(s); since = t; } else if (t - since > 5.3) { FAIL("the same phrase stayed longer than 5 s (or came twice in a row)"); return; } }
            for (size_t r = 0; r + 40 <= seen.size(); r += 40) { std::set<std::string> u(seen.begin() + r, seen.begin() + r + 40); if (u.size() != 40) FAIL("in round %zu only %zu different phrases were shown before one repeated, wanted all 40%s", r / 40, u.size(), u.size() == 39 ? ". One phrase of the shuffled list is always skipped: look at which one is returned by the very first call with thinking == true, it must be the one at position 0" : ""); }
            bool same = seen.size() >= 40; for (int i = 0; same && i < 40; i++) same = seen[i] == all[i]; if (same) FAIL("the phrases come in the order of the list: they are not shuffled"); if (seen.size() > 2) first[run] = seen[0] + seen[1] + seen[2];
            eq("current() after thinking ended", f.current(900, false), "");
        }
        if (first[0] == first[1]) FAIL("two different seeds give the same order"); Phrases e; e.set({}, 1); eq("current() with an empty list", e.current(5, true), ""); Phrases o; o.set({"only"}, 1); eq("current() with one phrase", o.current(5, true), "only"); eq("current() with one phrase, later", o.current(50, true), "only");
    }
    if (p == "speed") curve();
    if (p == "log") order();
    for (auto& [n, d] : scenes()) {
        const char* c = n.c_str(); (void)c;
        if (p == "header") { auto t = panel(c, 40, 28, 1360, 84, [&] { draw_header(canvas, d, 40, 28, 1360, 84); }); NEED("NickLabs AI"); NEED(d.address); NEED(d.build); NEED(duration(d.now)); if (d.model.empty()) NEED("No model loaded"); else NEED(d.model); if (d.soc_c) NEED("64"); else NOT("0 °C"); }
        if (p == "activity") {
            const std::string ph = d.phase == 2 ? "Sautéing..." : ""; auto t = panel(c, 40, 136, 1360, 300, [&] { draw_activity(canvas, d, ph, 40, 136, 1360, 300); });
            if (!d.problem.empty()) { NEED("Problem"); NEED("The graphics chip"); } else if (d.model.empty()) NEED("No model loaded"); else NEED(d.phase == 0 ? "Ready" : d.phase == 1 ? "Reading" : d.phase == 2 ? "Thinking" : "Writing");
            if (d.phase == 1) { NEED("40,352"); NEED("120,704"); NEED("33%"); } if (d.phase == 2) { NEED("Sautéing..."); NEED("812"); NEED("27 s"); } if (d.phase == 3) NEED("2,317"); if (d.phase != 0) NEED(duration(d.phase_s)); if (d.phase != 1) NOT("%"); }
        if (p == "numbers") { auto t = panel(c, 40, 460, 1360, 210, [&] { draw_numbers(canvas, d, 40, 460, 1360, 210); }); NEED("Context"); NEED("Graphics memory"); NEED("Requests"); NEED("Tokens"); NEED(number((unsigned long long)d.requests)); NEED(number(d.tokens_out)); if (d.context) { NEED("176,512"); NEED("4,448"); NEED(number((unsigned long long)d.context_used)); } for (auto& x : t) if (x.find("nan") != x.npos || x.find("inf") != x.npos || x.find("000000") != x.npos) FAIL("scene %s: strange number \"%s\"", c, x.c_str()); if (d.errors) NEED("3"); }
        if (p == "speed") { std::vector<uint32_t> empty; auto t = panel(c, 40, 694, 670, 346, [&] { draw_speed(canvas, d, 40, 694, 670, 346); }); NEED("Speed"); if (d.speed > 0) { char b[16]; snprintf(b, sizeof b, "%.1f", d.speed); NEED(b); NEED("tokens/s"); }
            if (d.phase == 2) { auto now = canvas.px; Dash z = d; z.speeds.assign(120, 0); panel(c, 40, 694, 670, 346, [&] { draw_speed(canvas, z, 40, 694, 670, 346); }); int df = 0; for (size_t i = 0; i < now.size(); i++) df += now[i] != canvas.px[i]; if (df < 800) FAIL("scene %s: the curve hardly changes with the values of d.speeds (%d pixels)", c, df); } }
        if (p == "log") { auto t = panel(c, 730, 694, 670, 346, [&] { draw_log(canvas, d, 730, 694, 670, 346); }); NEED("Log"); if (!d.log.empty()) { NEED(d.log.back().substr(0, 14)); if (n == "idle") NEED("23:41:09 INFO"); } else NEED("Nothing yet"); }
        if (p == "mood") { int m = mood(d), w = !d.problem.empty() ? 3 : d.phase == 3 ? 1 : 0; if (n == "reading") w = 0; if (m != w) FAIL("scene %s: mood is %d, expected %d", c, m, w); if (n == "writing") { Dash h = d; h.soc_c = 88; if (mood(h) != 2) FAIL("chip at 88 degrees: mood is %d, expected 2", mood(h)); h.problem = "x"; if (mood(h) != 3) FAIL("a problem must win over heat: mood is %d, expected 3", mood(h)); } }
    }
}
// plays every scene at 30 pictures a second: the figures move, stay in their box, and nothing is out of range (run with the sanitizers)
static void figures(const char* out) {
    auto& p = art.play; Dash d = scenes()[1].second; double t = 5; const char* names[] = {"football", "tennis", "dance", "chat", "idea", "book", "sleep", "hot", "alarm"};
    for (int k = 0; k < Play::KINDS; k++) {
        d.phase = k == Play::BOOK ? 1 : 0; d.prompt = 9000; d.read = 4100; d.soc_c = k == Play::HOT ? 88 : 60; d.problem = k == Play::ALARM ? "x" : ""; p.begin(k); std::vector<uint32_t> old; int still = 0, n = out ? 1500 : 5400, shots = 0; auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; i++) { t += 1 / 30.; p.until = t + 9; p.draw(d, t, mood(d)); if (p.kind != k) { FAIL("%s: the scene changed by itself", names[k]); return; } if (i % 15 == 0 && !out) { if (old == p.c.px) still++; old = p.c.px; } if (out && i % 25 == 20 && shots < 24) { char f[200]; snprintf(f, sizeof f, "%s/%s-%02d.jpg", out, names[k], shots++); std::vector<uint8_t> o(Play::W * Play::H * 3); for (size_t j = 0; j < p.c.px.size(); j++) { o[j * 3] = p.c.px[j] >> 16; o[j * 3 + 1] = p.c.px[j] >> 8; o[j * 3 + 2] = p.c.px[j]; } stbi_write_jpg(f, Play::W, Play::H, 3, o.data(), 88); } }
        if (still > 2) FAIL("%s: the picture stood still %d times", names[k], still); if (p.bits.size() > 300) FAIL("%s: too much confetti", names[k]);
        printf("%s %.2f ms a picture\n", names[k], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n);
    }
    if (out) return; std::set<int> seen; Dash e = scenes()[1].second; e.soc_c = 60; for (int i = 0; i < 40; i++) { p.until = 0; t += .1; const int was = p.kind; p.draw(e, t, mood(e)); if (p.kind == was) FAIL("the same scene twice in a row"); seen.insert(p.kind); } if (seen.size() < 6) FAIL("only %zu different scenes in 40 choices", seen.size());
    e.problem = "x"; p.draw(e, t += .1, mood(e)); if (p.kind != Play::ALARM) FAIL("a problem must show the alarm at once"); e.problem.clear(); e.soc_c = 90; p.draw(e, t += .1, mood(e)); if (p.kind != Play::HOT) FAIL("heat must show at once"); e.soc_c = 60; p.draw(e, t += .1, mood(e)); if (p.kind == Play::HOT) FAIL("the heat scene must end when it is cool again");
}
int main(int argc, char** argv) {
    if (argc < 4) return 2;
    FILE* f = fopen(argv[1], "rb"); if (!f) return 2; std::vector<uint8_t> b(8u << 20); b.resize(fread(b.data(), 1, b.size(), f)); fclose(f); Pack pack{b.data(), b.size()}; art.load(pack, canvas, 7);
    if (!canvas.regular.ok || !canvas.bold.ok || !art.back.w || !art.play.ok) { printf("the pack is incomplete\n"); return 2; }
    if (std::string(argv[2]) == "play") { figures(argv[3]); return 0; }
    if (std::string(argv[2]) == "check" && std::string(argv[3]) == "figures") { figures(nullptr); printf(bad ? "%d problems\n" : "PASS %d\n", bad); return bad ? 1 : 0; }
    if (std::string(argv[2]) == "check") { check(argv[3]); printf(bad ? "%d problems\n" : "PASS %d\n", bad); return bad ? 1 : 0; }
    for (auto& [n, d] : scenes()) { for (int i = 0; i < 70; i++) art.play.draw(d, d.now - 2.4 + i / 30., mood(d)); draw_dashboard(canvas, d, art); std::vector<uint8_t> o(1920 * 1080 * 3); for (size_t i = 0; i < canvas.px.size(); i++) { o[i * 3] = canvas.px[i] >> 16; o[i * 3 + 1] = canvas.px[i] >> 8; o[i * 3 + 2] = canvas.px[i]; } stbi_write_png((std::string(argv[3]) + "/" + n + ".png").c_str(), 1920, 1080, 3, o.data(), 1920 * 3); }
}
