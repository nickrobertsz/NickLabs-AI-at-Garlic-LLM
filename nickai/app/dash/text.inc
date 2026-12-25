inline std::string number(unsigned long long v) {
    if (v == 0) {
        return "0";
    }
    std::vector<std::string> groups;
    while (v > 0) {
        unsigned long long rem = v % 1000;
        v /= 1000;
        std::string part = std::to_string(rem);
        groups.push_back(part);
    }
    std::string result;
    int size = static_cast<int>(groups.size());
    for (int i = size - 1; i >= 0; --i) {
        std::string part = groups[i];
        if (i != size - 1) {
            while (part.length() < 3) {
                part = "0" + part;
            }
        }
        if (i != size - 1) {
            result += ",";
        }
        result += part;
    }
    return result;
}

inline std::string duration(double s) {
    if (s < 0) {
        return "0 s";
    }
    long long secs = static_cast<long long>(s);
    if (secs < 60) {
        return std::to_string(secs) + " s";
    } else if (secs < 3600) {
        long long mins = secs / 60;
        long long secs_val = secs % 60;
        std::string sec_str = std::to_string(secs_val);
        if (sec_str.length() < 2) {
            sec_str = "0" + sec_str;
        }
        return std::to_string(mins) + " min " + sec_str + " s";
    } else if (secs < 86400) {
        long long hours = secs / 3600;
        long long mins = (secs % 3600) / 60;
        std::string min_str = std::to_string(mins);
        if (min_str.length() < 2) {
            min_str = "0" + min_str;
        }
        return std::to_string(hours) + " h " + min_str + " min";
    } else {
        long long days = secs / 86400;
        long long hours = (secs % 86400) / 3600;
        return std::to_string(days) + " d " + std::to_string(hours) + " h";
    }
}
