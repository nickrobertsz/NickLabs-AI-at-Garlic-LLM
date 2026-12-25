struct Phrases {
    std::vector<std::string> phrases;
    std::vector<std::string> shuffled;
    size_t idx = 0;
    double nextChange = 0.0;
    bool started = false;
    std::mt19937 rng;

    void set(const std::vector<std::string>& all, uint32_t seed) {
        phrases = all;
        rng = std::mt19937(seed);
        if (phrases.empty()) {
            shuffled.clear();
            idx = 0;
            nextChange = 0.0;
            started = false;
            return;
        }
        if (phrases.size() == 1) {
            shuffled = phrases;
            idx = 0;
            nextChange = 0.0;
            started = false;
            return;
        }
        shuffled = phrases;
        std::shuffle(shuffled.begin(), shuffled.end(), rng);
        idx = 0;
        nextChange = 0.0;
        started = false;
    }

    std::string current(double now, bool thinking) {
        if (!thinking) return "";
        if (phrases.empty()) return "";
        if (phrases.size() == 1) return phrases[0];

        if (!started) {
            started = true;
            nextChange = now + 4.0;
        } else if (now >= nextChange) {
            if (idx < shuffled.size() - 1) {
                ++idx;
                nextChange = now + 4.0;
            } else {
                std::string lastShown = shuffled.back();
                std::vector<std::string> newShuffled = shuffled;
                while (true) {
                    std::shuffle(newShuffled.begin(), newShuffled.end(), rng);
                    if (newShuffled[0] != lastShown) break;
                }
                shuffled = newShuffled;
                idx = 0;
                nextChange = now + 4.0;
            }
        }
        return shuffled[idx];
    }
};
