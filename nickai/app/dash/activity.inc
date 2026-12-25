inline void draw_activity(Canvas& c, const Dash& d, const std::string& phrase, int x, int y, int w, int h)
{
    c.panel(x, y, w, h, 18, PANEL);
    const int margin = 24;
    int left = x + margin;
    int right = x + w - margin;
    int top = y + margin;

    if (!d.problem.empty()) {
        c.text(left, top, "Problem", 64, RED, true);
        c.text_fit(left, top + 92, d.problem, 32, WHITE, right - left, false);
        return;
    }

    if (d.model.empty()) {
        c.text(left, top, "No model loaded", 64, AMBER, true);
        return;
    }

    if (d.phase == 0) {
        c.text(left, top, "Ready", 64, GREEN, true);
        c.text(left, top + 92, "Waiting for a request", 32, SOFT, false);
        return;
    }

    if (d.phase == 1) {
        c.text(left, top, "Reading", 64, AMBER, true);
        std::string line = number(d.read) + " of " + number(d.prompt) + " tokens";
        int textWidth = c.width(line, 36, false);
        int maxLineWidth = right - left;
        if (textWidth > maxLineWidth) {
            line = line.substr(0, textWidth - maxLineWidth) + "...";
            textWidth = c.width(line, 36, false);
        }
        c.text(left, top + 92, line, 36, SOFT, false);
        int pct = 0;
        if (d.prompt > 0) {
            pct = static_cast<int>(d.read * 100.0 / d.prompt);
        }
        std::string pctStr = std::to_string(pct) + "%";
        int pctWidth = c.width(pctStr, 36, false);
        int pctX = right - pctWidth;
        c.text(pctX, top + 92, pctStr, 36, SOFT, false);
        double part = (d.prompt > 0) ? static_cast<double>(d.read) / d.prompt : 0.0;
        c.bar(left, top + 156, right - left, 28, part, AMBER, TRACK);
        if (d.phase_s > 0.0) {
            int durWidth = c.width(duration(d.phase_s), 40, false);
            c.text(right - durWidth, top, duration(d.phase_s), 40, SOFT, false);
        }
        if (!d.agent.empty()) {
            c.text(left, y + h - 48, "for " + d.agent, 26, SOFT, false);
        }
        return;
    }

    if (d.phase == 2) {
        c.text(left, top, "Thinking", 64, BLUE, true);
        if (d.phase_s > 0.0) {
            int durWidth = c.width(duration(d.phase_s), 40, false);
            c.text(right - durWidth, top, duration(d.phase_s), 40, SOFT, false);
        }
        c.text_fit(left, top + 92, phrase, 52, WHITE, right - left, true);
        c.text(left, top + 166, number(d.thought) + " tokens", 32, SOFT, false);
        if (!d.agent.empty()) {
            c.text(left, y + h - 48, "for " + d.agent, 26, SOFT, false);
        }
        return;
    }

    if (d.phase == 3) {
        c.text(left, top, "Writing", 64, GREEN, true);
        if (d.phase_s > 0.0) {
            int durWidth = c.width(duration(d.phase_s), 40, false);
            c.text(right - durWidth, top, duration(d.phase_s), 40, SOFT, false);
        }
        c.text(left, top + 92, number(d.written) + " tokens", 32, SOFT, false);
        if (!d.agent.empty()) {
            c.text(left, y + h - 48, "for " + d.agent, 26, SOFT, false);
        }
        return;
    }
}
