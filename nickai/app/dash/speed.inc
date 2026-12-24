inline void draw_speed(Canvas& c, const Dash& d, int x, int y, int w, int h) {
    c.panel(x, y, w, h, 18, PANEL); c.text(x + 24, y + 18, "Speed", 28, SOFT); char b[32]; snprintf(b, sizeof b, "%.1f tokens/s", d.speed);
    if (d.speed > 0) c.text(x + w - 24 - c.width(b, 32, true), y + 16, b, 32, WHITE, true);
    const int l = x + 24, t = y + 72, W = w - 48, H = h - 100; float top = 10; for (float v : d.speeds) top = std::max(top, v);
    for (int i = 0; i <= 2; i++) c.rect(l, t + H * i / 2, W, 1, LINE);
    const int n = int(d.speeds.size()); for (int i = 1; i < n; i++) c.line(l + W * float(i - 1 + 120 - n) / 119, t + H * (1 - d.speeds[i - 1] / top), l + W * float(i + 120 - n) / 119, t + H * (1 - d.speeds[i] / top), 3, BLUE);
}
