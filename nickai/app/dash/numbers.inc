inline void draw_numbers(Canvas& c, const Dash& d, int x, int y, int w, int h) {
    int panel_width = (w - 60) / 4;
    int current_left = x;

    // Panel 1: Context
    {
        c.panel(current_left, y, panel_width, h, 18, PANEL);
        int left = current_left;
        c.text(left + 22, y + 18, "Context", 26, SOFT, false);
        std::string value = number(d.context_used);
        c.text_fit(left + 22, y + 58, value, 46, WHITE, panel_width - 44, true);
        std::string small = "of " + number(d.context);
        c.text_fit(left + 22, y + 118, small, 24, SOFT, panel_width - 44, false);
        double part = 0.0;
        if (d.context > 0) {
            part = static_cast<double>(d.context_used) / d.context;
        }
        c.bar(left + 22, y + h - 38, panel_width - 44, 14, part, BLUE, TRACK);
    }

    current_left += panel_width + 20;

    // Panel 2: Graphics memory
    {
        c.panel(current_left, y, panel_width, h, 18, PANEL);
        int left = current_left;
        c.text(left + 22, y + 18, "Graphics memory", 26, SOFT, false);
        std::string value = number(static_cast<unsigned long long>(d.gpu_mib)) + " MiB";
        c.text_fit(left + 22, y + 58, value, 46, WHITE, panel_width - 44, true);
        std::string small = "of " + number(static_cast<unsigned long long>(d.gpu_total_mib)) + " MiB";
        c.text_fit(left + 22, y + 118, small, 24, SOFT, panel_width - 44, false);
        double part = 0.0;
        if (d.gpu_total_mib > 0) {
            part = static_cast<double>(d.gpu_mib) / d.gpu_total_mib;
        }
        c.bar(left + 22, y + h - 38, panel_width - 44, 14, part, GREEN, TRACK);
    }

    current_left += panel_width + 20;

    // Panel 3: Requests
    {
        c.panel(current_left, y, panel_width, h, 18, PANEL);
        int left = current_left;
        c.text(left + 22, y + 18, "Requests", 26, SOFT, false);
        std::string value = number(d.requests);
        c.text_fit(left + 22, y + 58, value, 46, WHITE, panel_width - 44, true);
        std::string small = number(d.queued) + " waiting, " + number(d.errors) + " errors";
        c.text_fit(left + 22, y + 118, small, 24, SOFT, panel_width - 44, false);
    }

    current_left += panel_width + 20;

    // Panel 4: Tokens
    {
        c.panel(current_left, y, panel_width, h, 18, PANEL);
        int left = current_left;
        c.text(left + 22, y + 18, "Tokens", 26, SOFT, false);
        std::string value = number(d.tokens_out);
        c.text_fit(left + 22, y + 58, value, 46, WHITE, panel_width - 44, true);
        std::string small = "written, " + number(d.tokens_in) + " read";
        c.text_fit(left + 22, y + 118, small, 24, SOFT, panel_width - 44, false);
    }
}
