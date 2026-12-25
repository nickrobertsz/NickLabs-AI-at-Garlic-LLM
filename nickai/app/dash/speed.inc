inline void draw_speed(Canvas& c, const Dash& d, int x, int y, int w, int h)
{
    c.panel(x, y, w, h, 18, PANEL);

    const int margin = 24;
    int curve_top = y + 72;
    int curve_bottom = y + h - 28;
    int curve_left = x + margin;
    int curve_right = x + w - margin;

    int curve_width = curve_right - curve_left;
    int curve_height = curve_bottom - curve_top;
    int mid_y = (curve_top + curve_bottom) / 2;

    c.text(x + margin, y + margin, "Speed", 28, SOFT, false);

    if (d.speed > 0) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%.1f tokens/s", d.speed);
        std::string speed_str(buf);
        int wd = c.width(speed_str, 32, true);
        int sx = x + w - margin - wd;
        c.text(sx, y + margin, speed_str, 32, WHITE, true);
    }

    if (d.speeds.size() < 2) {
        c.rect(curve_left, curve_top, curve_width, 1, LINE);
        c.rect(curve_left, mid_y, curve_width, 1, LINE);
        c.rect(curve_left, curve_bottom, curve_width, 1, LINE);
        return;
    }

    int n = static_cast<int>(d.speeds.size());
    if (n > 120) n = 120;

    double step = static_cast<double>(curve_width) / 119.0;

    double top = 10;
    for (int i = 0; i < n; ++i) top = std::max(top, static_cast<double>(d.speeds[i]));

    int px_prev = 0;
    int yv_prev = 0;

    for (int i = 0; i < n; ++i) {
        double val = d.speeds[i];
        int px = curve_right - static_cast<int>(std::round((n - 1 - i) * step));
        int yv;
        if (val >= top) {
            yv = curve_top;
        } else if (val <= 0.0) {
            yv = curve_bottom;
        } else {
            double frac = val / top;
            yv = curve_bottom - static_cast<int>(frac * curve_height);
        }

        if (i > 0) {
            c.line(px_prev, yv_prev, px, yv, 3, BLUE);
        }
        px_prev = px;
        yv_prev = yv;
    }

    c.rect(curve_left, curve_top, curve_width, 1, LINE);
    c.rect(curve_left, mid_y, curve_width, 1, LINE);
    c.rect(curve_left, curve_bottom, curve_width, 1, LINE);
}
