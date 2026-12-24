inline void draw_log(Canvas& c, const Dash& d, int x, int y, int w, int h) {
    c.panel(x, y, w, h, 18, PANEL); c.text(x + 24, y + 18, "Log", 28, SOFT); if (d.log.empty()) c.text(x + 24, y + 72, "Nothing yet", 22, SOFT);
    int at = y + 66; for (size_t i = d.log.size() > 8 ? d.log.size() - 8 : 0; i < d.log.size(); i++, at += 33) { auto& s = d.log[i]; c.text_fit(x + 24, at, s, 21, s.find("ERROR") != s.npos ? RED : s.find("WARN") != s.npos ? AMBER : WHITE, w - 48); }
}
