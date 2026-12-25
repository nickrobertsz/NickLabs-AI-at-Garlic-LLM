inline void draw_log(Canvas& c, const Dash& d, int x, int y, int w, int h)
{
    c.panel(x, y, w, h, 18, PANEL);

    const int margin = 24;
    const int content_x = x + margin;
    const int content_y = y + 18;

    c.text(content_x, content_y, "Log", 28, SOFT, false);

    if (d.log.empty()) {
        c.text(content_x, y + 72, "Nothing yet", 22, SOFT, false);
        return;
    }

    int limit = 8;
    if (static_cast<int>(d.log.size()) < limit) {
        limit = static_cast<int>(d.log.size());
    }
    int start = static_cast<int>(d.log.size()) - limit;

    int y_offset = y + 66;
    int max_width = w - 48;

    for (int i = 0; i < limit; ++i) {
        const std::string& line = d.log[start + i];
        int color = (line.find("ERROR") != std::string::npos) ? RED :
                    (line.find("WARN") != std::string::npos) ? AMBER : WHITE;
        c.text_fit(content_x, y_offset, line, 21, color, max_width, false);
        y_offset += 33;
    }
}
