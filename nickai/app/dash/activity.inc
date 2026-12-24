inline void draw_activity(Canvas& c, const Dash& d, const std::string& phrase, int x, int y, int w, int h) {
    const char* n[4] = {"Ready", "Reading", "Thinking", "Writing"}; const uint32_t col[4] = {GREEN, AMBER, BLUE, GREEN}; const int p = std::max(0, std::min(3, d.phase));
    c.panel(x, y, w, h, 18, PANEL); const int l = x + 32, m = w - 64;
    if (!d.problem.empty()) { c.text(l, y + 28, "Problem", 64, RED, true); c.text_fit(l, y + 124, d.problem, 32, WHITE, m); return; }
    if (d.model.empty()) { c.text(l, y + 28, "No model loaded", 64, AMBER, true); return; }
    c.text(l, y + 28, n[p], 64, col[p], true); if (!p) { c.text(l, y + 124, "Waiting for a request", 32, SOFT); return; }
    std::string t = duration(d.phase_s); c.text(x + w - 32 - c.width(t, 40), y + 42, t, 40, SOFT);
    if (p == 1) { double f = d.prompt > 0 ? double(d.read) / d.prompt : 0; c.text(l, y + 124, number(d.read) + " of " + number(d.prompt) + " tokens", 36, WHITE); std::string q = std::to_string(int(f * 100)) + "%"; c.text(x + w - 32 - c.width(q, 36, true), y + 124, q, 36, WHITE, true); c.bar(l, y + 196, m, 28, f, AMBER, TRACK); }
    else { if (p == 2) c.text_fit(l, y + 122, phrase, 52, WHITE, m, true); c.text(l, y + 210, number(p == 2 ? d.thought : d.written) + " tokens", 36, SOFT); }
    if (!d.agent.empty()) c.text_fit(l, y + 252, "for " + d.agent, 26, SOFT, m);
}
