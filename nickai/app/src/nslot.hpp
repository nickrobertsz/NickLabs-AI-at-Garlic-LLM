// SPDX-License-Identifier: GPL-3.0-or-later
// C10 trial slots: the installed package is the permanent known-good build. At startup it may hand over to ONE build staged
// under <data>/slots/<name>/eboot.bin and described by <data>/slot.json. A trial has a bounded number of starts and must be
// confirmed from outside before its deadline; otherwise the package runs again. Every start is counted BEFORE the hand-over,
// so a build that dies instantly cannot loop. A process recognises itself by its compiled-in build name, not by arguments.
#pragma once
#include "nassets.hpp"
#include "nconfig.hpp"
#include <string>
namespace nslot {
struct Plan { bool exec = false, candidate = false; std::string path, note; };
inline std::string file(const std::string& data) { return data + "/slot.json"; }
inline std::string dir(const std::string& data, const std::string& name) { return data + "/slots/" + name; }
inline bool valid_name(const std::string& n) {
    if (n.empty() || n.size() > 48 || n[0] == '.') return false;
    for (char c : n) if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.')) return false;
    return true;
}
inline bool well_formed(const Json& j) {
    if (!j.is_object()) return false;
    for (const char* k : {"name", "build", "sha256", "state"}) if (!j.contains(k) || !j[k].is_string()) return false;
    for (const char* k : {"bytes", "attempts", "max_attempts", "confirm_s"}) if (!j.contains(k) || !j[k].is_number_integer() || j[k].get<int64_t>() < 0) return false;
    return valid_name(j["name"].get<std::string>()) && j["sha256"].get<std::string>().size() == 64;
}
inline Json read(const std::string& data) {
    std::string t; if (!read_file_small(file(data), t, 65536)) return nullptr;
    Json j = Json::parse(t, nullptr, false);
    return well_formed(j) ? j : Json(nullptr);
}
inline bool write(const std::string& data, const Json& j) { return write_file_atomic(file(data), j.dump(2)); }
inline bool fail(const std::string& data, Json j, const std::string& why) { j["state"] = "failed"; j["reason"] = why; return write(data, j); }
inline std::string verify(const std::string& data, const Json& j) {
    const auto p = dir(data, j["name"]) + "/eboot.bin";
    const uint64_t want = j["bytes"].get<uint64_t>();
    if (want < 64) return "eboot size invalid";
    try { if (nassets::sha_file(p, want) != j["sha256"].get<std::string>()) return "eboot hash mismatch"; }
    catch (const std::exception& e) { return std::string("eboot rejected: ") + e.what(); }
    return "";
}
// Startup decision. Never throws; any doubt means "run this process".
inline Plan decide(const std::string& data, const std::string& my_build) {
    Plan p;
    try {
        Json j = read(data);
        if (j.is_null()) { p.note = "no slot"; return p; }
        const std::string state = j["state"];
        if (j["build"] == my_build) { p.candidate = state == "trial" || state == "good"; p.note = "running slot " + j["name"].get<std::string>() + " (" + state + ")"; return p; }
        if (state != "trial" && state != "good") { p.note = "slot is " + state; return p; }
        if (j["attempts"].get<int64_t>() >= j["max_attempts"].get<int64_t>()) { fail(data, j, "start limit reached"); p.note = "slot rejected: start limit reached"; return p; }
        const auto bad = verify(data, j);
        if (!bad.empty()) { fail(data, j, bad); p.note = "slot rejected: " + bad; return p; }
        j["attempts"] = j["attempts"].get<int64_t>() + 1;
        if (!write(data, j)) { p.note = "slot skipped: cannot record the start"; return p; }
        p.exec = true; p.path = dir(data, j["name"]) + "/eboot.bin"; p.note = "handing over to slot " + j["name"].get<std::string>();
    } catch (const std::exception& e) { p = Plan{}; p.note = std::string("slot ignored: ") + e.what(); }
    return p;
}
struct Result { int status = 200; std::string error; bool restart = false; };
inline Result activate(const std::string& data, const std::string& my_build, const Json& b) {
    Json j = {{"name", b.value("name", std::string())}, {"build", b.value("build", std::string())}, {"sha256", b.value("sha256", std::string())},
              {"bytes", b.value("bytes", int64_t(0))}, {"state", "trial"}, {"attempts", 0}, {"max_attempts", b.value("max_attempts", int64_t(2))}, {"confirm_s", b.value("confirm_s", int64_t(900))}};
    if (!well_formed(j) || j["build"].get<std::string>().empty() || j["max_attempts"] < 1 || j["max_attempts"] > 5 || j["confirm_s"] < 1) return {400, "invalid slot description"};
    if (j["build"] == my_build) return {409, "that build is already running"};
    const auto bad = verify(data, j);
    if (!bad.empty()) return {422, bad};
    if (!write(data, j)) return {500, "cannot write slot.json"};
    return {202, "", true};
}
inline Result confirm(const std::string& data, const std::string& my_build) {
    Json j = read(data);
    if (j.is_null() || j["build"] != my_build || (j["state"] != "trial" && j["state"] != "good")) return {409, "this process is not the slot under trial"};
    j["state"] = "good"; j["attempts"] = 0; j["max_attempts"] = 3;
    return write(data, j) ? Result{} : Result{500, "cannot write slot.json"};
}
// a restart that was asked for (other model, release) is not a failed start of a kept build
inline void asked_restart(const std::string& data, const std::string& my_build) {
    Json j = read(data);
    if (!j.is_null() && j["build"] == my_build && j["state"] == "good" && j["attempts"] != 0) { j["attempts"] = 0; write(data, j); }
}
inline Result rollback(const std::string& data, const std::string& why) {
    Json j = read(data);
    if (j.is_null()) return {409, "no slot"};
    return fail(data, j, why) ? Result{202, "", true} : Result{500, "cannot write slot.json"};
}
}
