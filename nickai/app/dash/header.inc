inline void draw_header(Canvas& c, const Dash& d, int x, int y, int w, int h) {
    c.panel(x, y, w, h, 18, PANEL);
    int margin = 24;
    int text_x = x + margin;
    int text_y = y + 20;

    int title_width = c.text(text_x, text_y, "NickLabs AI", 38, WHITE, true);
    std::string model_text = d.model.empty() ? "No model loaded" : d.model;
    int model_x = text_x + title_width + 28;
    c.text(model_x, text_y + 7, model_text, 28, d.model.empty() ? AMBER : BLUE, false);

    std::string right_text = d.address + "   " + d.build + "   " + ("on for " + duration(d.now));
    if (d.soc_c != 0) {
        right_text += "   " + std::to_string(d.soc_c) + " °C";
    }

    int right_edge = x + w - 28;
    int text_width_right = c.width(right_text, 26, false);
    int text_x_right = right_edge - text_width_right;
    c.text(text_x_right, text_y + 8, right_text, 26, SOFT, false);
}
