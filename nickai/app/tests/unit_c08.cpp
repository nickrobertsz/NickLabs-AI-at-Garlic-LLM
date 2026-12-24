// C08: config keys ctx_blocks / kernels_override and the pinned kernels override (nassets::Bundle::pin_kernels_override).
// Usage: unit_c08 <kernels_nb3.bin>
#include "nconfig.hpp"
#include "nassets.hpp"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sys/stat.h>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::cerr << "FAIL line " << __LINE__ << ": " #c "\n"; fails++; } } while (0)

static void copy(const std::string& a, const std::string& b) { std::ifstream i(a, std::ios::binary); std::ofstream o(b, std::ios::binary); o << i.rdbuf(); }

int main(int argc, char** argv) {
    assert(argc == 2 || argc == 3);
    // ---- config
    NativeConfig c;
    CHECK(c.ctx_blocks == 2 && c.kernels_override.empty());
    std::vector<std::string> rk;
    CHECK(c.apply(Json{{"ctx_blocks", 3}, {"kernels_override", "kernels_nb3.bin"}}, &rk).empty());
    CHECK(c.ctx_blocks == 3 && c.kernels_override == "kernels_nb3.bin" && rk.size() == 2);
    CHECK(!c.apply(Json{{"ctx_blocks", 1}}).empty());
    CHECK(!c.apply(Json{{"ctx_blocks", 17}}).empty());
    CHECK(!c.apply(Json{{"ctx_blocks", "3"}}).empty());
    for (const char* bad : {"../kernels_nb3.bin", "/data/kernels_nb3.bin", "kernels.txt", "evil.bin", "kernels.bin.sh", "kernels/x.bin"})
        CHECK(!c.apply(Json{{"kernels_override", bad}}).empty());
    CHECK(c.apply(Json{{"kernels_override", ""}}).empty() && c.kernels_override.empty());
    CHECK(c.to_json().contains("ctx_blocks") && c.to_json().contains("kernels_override"));
    // C08b: mtp switch (default on; restart key; must be a bool)
    { NativeConfig m; CHECK(m.mtp == true); std::vector<std::string> rk2; CHECK(m.apply(Json{{"mtp", false}}, &rk2).empty()); CHECK(!m.mtp && rk2.size() == 1 && rk2[0] == "mtp");
      CHECK(!m.apply(Json{{"mtp", "no"}}).empty()); CHECK(!m.apply(Json{{"mtp", 0}}).empty()); CHECK(m.to_json().contains("mtp") && m.to_json()["mtp"] == false); }

    // ---- pin (the Bundle ctor needs a bundle; use the method on a default-constructed-like object via a minimal subclass)
    struct B : nassets::Bundle { B() : nassets::Bundle() {} };
    char tmpl[] = "/tmp/unit_c08_XXXXXX"; std::string d = mkdtemp(tmpl);
    B b;
    CHECK(!b.pin_kernels_override(d, "kernels_nb3.bin").empty());          // missing
    copy(argv[1], d + "/kernels_nb3.bin");
    CHECK(b.pin_kernels_override(d, "kernels_nb3.bin").empty());           // pinned + valid
    CHECK(b.kernels_name == d + "/kernels_nb3.bin");
    copy(argv[1], d + "/kernels_nb9.bin");
    CHECK(!b.pin_kernels_override(d, "kernels_nb9.bin").empty());          // not pinned in this build
    if (argc > 2) {   // C08b: the 32K (nb4) pack is pinned; a copy of nb3 under the nb4 name is rejected (hash mismatch)
        copy(argv[2], d + "/kernels_nb4.bin"); B b4; CHECK(b4.pin_kernels_override(d, "kernels_nb4.bin").empty());
        copy(argv[1], d + "/kernels_nb4.bin"); B b5; CHECK(!b5.pin_kernels_override(d, "kernels_nb4.bin").empty() && b5.kernels_name == "kernels.bin"); }
    { std::fstream f(d + "/kernels_nb3.bin", std::ios::in | std::ios::out | std::ios::binary); f.seekp(100); f.put('\x55'); }
    B b2;
    CHECK(!b2.pin_kernels_override(d, "kernels_nb3.bin").empty() && b2.kernels_name == "kernels.bin");   // tampered
    std::cout << (fails ? "FAIL" : "PASS") << " unit_c08 (" << fails << " failures)\n";
    return fails ? 1 : 0;
}
