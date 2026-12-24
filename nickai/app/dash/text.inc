inline std::string number(unsigned long long v) { std::string s = std::to_string(v); for (int i = int(s.size()) - 3; i > 0; i -= 3) s.insert(size_t(i), ","); return s; }
inline std::string duration(double s) {
    long long t = s > 0 ? (long long)s : 0; char b[48];
    if (t < 60) snprintf(b, sizeof b, "%lld s", t); else if (t < 3600) snprintf(b, sizeof b, "%lld min %02lld s", t / 60, t % 60);
    else if (t < 86400) snprintf(b, sizeof b, "%lld h %02lld min", t / 3600, t / 60 % 60); else snprintf(b, sizeof b, "%lld d %lld h", t / 86400, t / 3600 % 24);
    return b;
}
