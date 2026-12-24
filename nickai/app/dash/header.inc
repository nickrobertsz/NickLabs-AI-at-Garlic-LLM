inline void draw_header(Canvas& c, const Dash& d, int x, int y, int w, int h) {
    c.panel(x, y, w, h, 18, PANEL); int at = x + 28; at += c.text(at, y + 22, "NickLabs AI", 38, WHITE, true) + 28;
    c.text_fit(at, y + 28, d.model.empty() ? "No model loaded" : d.model, 28, d.model.empty() ? AMBER : BLUE, 520);
    std::string r = d.address + "   " + d.build + "   on for " + duration(d.now); if (d.soc_c) r += "   " + std::to_string(d.soc_c) + " °C";
    c.text(x + w - 28 - c.width(r, 26), y + 29, r, 26, SOFT);
}
