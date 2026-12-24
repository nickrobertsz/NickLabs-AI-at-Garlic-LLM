inline void draw_numbers(Canvas& c, const Dash& d, int x, int y, int w, int h) {
    const int g = 20, tw = (w - 3 * g) / 4; const char* n[4] = {"Context", "Graphics memory", "Requests", "Tokens"};
    std::string a[4] = {number(d.context_used), number((unsigned long long)d.gpu_mib) + " MiB", number(d.requests), number(d.tokens_out)};
    std::string b[4] = {"of " + number(d.context), "of " + number((unsigned long long)d.gpu_total_mib) + " MiB", std::to_string(d.queued) + " waiting, " + number(d.errors) + " errors", "written, " + number(d.tokens_in) + " read"};
    for (int i = 0; i < 4; i++) { const int l = x + i * (tw + g); c.panel(l, y, tw, h, 18, PANEL); c.text(l + 22, y + 18, n[i], 26, SOFT); c.text_fit(l + 22, y + 58, a[i], 46, WHITE, tw - 44, true); c.text_fit(l + 22, y + 118, b[i], 24, SOFT, tw - 44); }
    c.bar(x + 22, y + h - 38, tw - 44, 14, d.context ? double(d.context_used) / d.context : 0, BLUE, TRACK); c.bar(x + tw + g + 22, y + h - 38, tw - 44, 14, d.gpu_total_mib > 0 ? d.gpu_mib / d.gpu_total_mib : 0, GREEN, TRACK);
}
