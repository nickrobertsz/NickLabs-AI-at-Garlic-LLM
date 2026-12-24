struct Phrases {
    std::vector<std::string> list; std::mt19937 rng; size_t at = 0; double next = 0; bool on = false; std::string shown;
    void set(const std::vector<std::string>& all, uint32_t seed) { list = all; rng.seed(seed); at = list.size(); on = false; shown.clear(); }
    std::string current(double now, bool thinking) {
        if (!thinking || list.empty()) { on = false; return ""; }
        if (!on || now >= next) {
            if (at >= list.size()) { std::shuffle(list.begin(), list.end(), rng); if (list.size() > 1 && list[0] == shown) std::swap(list[0], list.back()); at = 0; }
            shown = list[at++]; next = now + 4; on = true;
        }
        return shown;
    }
};
