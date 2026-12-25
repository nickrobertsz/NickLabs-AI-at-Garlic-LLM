// SPDX-License-Identifier: GPL-3.0-or-later
// NickLabs AI on Garlic LLM (title NLNA00001): PS4-hosted Ollama/OpenAI compatible server on the Garlic GPU engine.
#include "boot_log.hpp"
#include "garlic_backend.hpp"
#ifdef __ORBIS__
#include "nvideo.hpp"
#endif
#include "napi.hpp"
#include "nassets.hpp"
#include "nworker.hpp"
#include "nflex.hpp"
#include "nslot.hpp"
#include <chrono>
#include <csignal>
#include <thread>
#ifdef __ORBIS__
extern "C" {
#include <orbis/Net.h>
#include <orbis/NetCtl.h>
#include <orbis/Sysmodule.h>
#include <orbis/SystemService.h>
}
#endif
#ifdef __ORBIS__
__attribute__((constructor(101))) static void early_entry() { sceKernelDebugOutText(0, "NLN01 crt_constructor nicklabs-native 00.08\n"); }
#endif
// Host builds (tests only) may relocate the data directory and tune the watchdog through the environment; the console build has none of this.
static std::string data_dir_path() {
#ifndef __ORBIS__
    if (const char* e = getenv("NATIVE_DATA_DIR")) return e;
#endif
    return "/data/nicklabs-native";
}
static const std::string kDataDir = data_dir_path();
static int env_ms(const char* name, int dflt) {
#ifndef __ORBIS__
    if (const char* e = getenv(name)) return atoi(e);
#else
    (void)name;
#endif
    return dflt;
}
static bool platform_init(std::string& err) {
#ifdef __ORBIS__
    struct Step { const char* name; int rc; };
    auto chk = [&](const char* name, int rc) { boot::record(name, rc); if (rc) { err = std::string(name) + " rc=" + std::to_string(rc); return false; } return true; };
    boot::enter("net_init");
    if (!chk("net_module", sceSysmoduleLoadModuleInternal(ORBIS_SYSMODULE_INTERNAL_NET))) return false;
    if (!chk("netctl_module", sceSysmoduleLoadModuleInternal(ORBIS_SYSMODULE_INTERNAL_NETCTL))) return false;
    if (!chk("net_init", sceNetInit())) return false;
    if (!chk("netctl_init", sceNetCtlInit())) return false;
    OrbisNetCtlInfo info{}; bool ready = false;
    for (int i = 0; i < 90 && !ready; i++) {
        if (sceNetCtlGetInfo(ORBIS_NET_CTL_INFO_IP_ADDRESS, &info) == 0 && info.ip_address[0] && std::string(info.ip_address) != "0.0.0.0") { ready = true; break; }
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    if (!ready) { err = "network_not_ready"; return false; }
    boot::line(std::string("ip_address=") + info.ip_address);
    sceSystemServiceHideSplashScreen();
#else
    (void)err;
#endif
    return true;
}
// Host processes announce only when given a simulated interface. All host
// datagrams stay on loopback, including when running the legacy app suite.
static bool interface_id(std::string& ip, std::string& id) {
    std::string mac;
#ifdef __ORBIS__
    OrbisNetCtlInfo info{};
    if (sceNetCtlGetInfo(ORBIS_NET_CTL_INFO_ETHER_ADDR, &info)) return false;
    mac.assign(info.ether_addr, 6);
    if (sceNetCtlGetInfo(ORBIS_NET_CTL_INFO_IP_ADDRESS, &info)) return false;
    ip = info.ip_address;
#else
    const char* host_ip = getenv("NATIVE_LOOPBACK_IP"), *host_mac = getenv("NATIVE_TEST_MAC");
    if (!host_ip || !host_mac || !NativeConfig::in_cidr(host_ip, "127.0.0.0/8")) return false;
    ip = host_ip;
    unsigned octets[6]; int consumed = 0;
    if (sscanf(host_mac, "%2x:%2x:%2x:%2x:%2x:%2x%n", &octets[0], &octets[1], &octets[2],
               &octets[3], &octets[4], &octets[5], &consumed) != 6 || consumed != 17) return false;
    for (unsigned octet : octets) mac.push_back(char(octet));

#endif
    if (mac == std::string(6, 0) || mac == std::string(6, char(0xff))) return false;
    id = "ps4-" + nassets::sha_bytes(mac).substr(0, 16);
    return true;
}
static void announce(napi::Api& api, std::string ip, int port) {
    nstage::Socket udp(socket(AF_INET, SOCK_DGRAM, 0));
    int one = 1;
    auto local = nstage::address(ip, 0);
    if (udp.fd < 0 || bind(udp.fd, (sockaddr*)&local, sizeof local) ||
        setsockopt(udp.fd, SOL_SOCKET, SO_BROADCAST, &one, sizeof one)) {
        boot::line("discovery socket unavailable"); return;
    }
#ifdef __ORBIS__
    const char* destinations[] = {"255.255.255.255", "239.255.41.34"};
#else
    const char* destinations[] = {"127.0.0.1"};
#endif
    for (;;) {
        auto message = api.announcement(ip, port);
        auto beacon = message.dump();
        if (beacon.size() > 16384 && message["worker"].is_object()) {
            // Advertise a digest of the full list when it outgrows an O1 datagram.
            auto& worker = message["worker"];
            worker["cache_list_sha256"] = nassets::sha_bytes(worker.at("cached_partitions").dump());
            worker.erase("cached_partitions");
            beacon = message.dump();
            if (beacon.size() > 16384) {
                message["models"] = Json::array();
                if (message["loaded"] != "") message["models"].push_back(message["loaded"]);
                beacon = message.dump();
            }
        }
        for (auto dest : destinations) {
            auto addr = nstage::address(dest, 41434);
            sendto(udp.fd, beacon.data(), beacon.size(), 0, (sockaddr*)&addr, sizeof addr);
        }
        std::this_thread::sleep_for(std::chrono::seconds(2));
    }
}
static bool start_stage(napi::Api& api, int port) {
    auto listener = std::make_shared<nstage::Socket>(socket(AF_INET, SOCK_STREAM, 0));
    auto addr = nstage::address("0.0.0.0", port);
    int one = 1;
    setsockopt(listener->fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (bind(listener->fd, (sockaddr*)&addr, sizeof addr) || listen(listener->fd, 8)) return false;
    return nhttp::spawn([listener, &api] {
        for (;;) {
            sockaddr_in peer{}; socklen_t len = sizeof peer;
            nstage::Socket sock(accept(listener->fd, (sockaddr*)&peer, &len));
            if (sock.fd < 0) { if (errno == EINTR) continue; boot::line("stage accept failed"); return; }
            char ip[INET_ADDRSTRLEN];
            if (inet_ntop(AF_INET, &peer.sin_addr, ip, sizeof ip)) {
                try { api.stage_connection(sock.fd, ip); }
                catch (const std::exception& e) { boot::line(e.what()); }
            }
        }
    }, 4u << 20);
}
static bool relaunch_app(std::string& why, const char* path = nullptr) {
#ifdef __ORBIS__
    const char* args[] = {nullptr};
    if (!path) path = "/app0/eboot.bin";   // the package decides again whether a slot runs
    boot::line(std::string("relaunch requested: sceSystemServiceLoadExec(") + path + ")");
    int rc = sceSystemServiceLoadExec(path, args);
    why = "sceSystemServiceLoadExec rc=" + std::to_string(rc);
    return false;   // success never returns
#else
    if (const char* app0 = getenv("NATIVE_HOST_APP0")) {   // slot tests: a real process replacement, like the console
        if (!path) path = app0;
        for (int fd = 3; fd < 1024; fd++) close(fd);
        sigset_t none; sigemptyset(&none); sigprocmask(SIG_SETMASK, &none, nullptr);   // exec keeps the crash handler's blocked signal
        execl(path, path, (char*)nullptr);
        why = "execl errno=" + std::to_string(errno); return false;
    }
    if (FILE* f = fopen((kDataDir + "/relaunch.marker").c_str(), "a")) { fputs("relaunch requested\n", f); fclose(f); }   // host tests observe the request here
    why = "relaunch is only available on the console"; return false;
#endif
}
static std::string trusted_path() {
#ifndef __ORBIS__
    if (const char* e = getenv("NATIVE_TRUSTED")) return e;
#endif
    return "/app0/trusted-assets.json";
}
static void load_config(NativeConfig& cfg) {
    for (const char* name : {"config.json", "config.local.json"}) {   // operator-staged (FTP, root-owned) then app-written overrides
        std::string t; if (!read_file_small(kDataDir + "/" + name, t)) continue;
        Json j = Json::parse(t, nullptr, false);
        if (!j.is_object()) { boot::line(std::string("config ignored (not JSON): ") + name); continue; }
        std::string e = cfg.apply(j);   // a key of a newer version must not throw away the other settings
        while (e.rfind("unknown key ", 0) == 0 && j.erase(e.substr(12))) { boot::line(std::string("config: ignored in ") + name + ": " + e); e = cfg.apply(j); }
        boot::line(e.empty() ? std::string("config loaded: ") + name : std::string("config rejected: ") + name + ": " + e);
    }
}
int main(int, char**) {
    boot::init(); boot::handlers(); boot::install_terminate();
    std::signal(SIGPIPE, SIG_IGN);
    boot::record("build_nicklabs_native_00_08");
    const auto slot = nslot::decide(kDataDir, NATIVE_BUILD);
    boot::line("slot build=" NATIVE_BUILD " " + slot.note);
    if (slot.exec) {
        std::string why; relaunch_app(why, slot.path.c_str());
        boot::line("slot hand-over refused, running the installed package: " + why);
        Json j = nslot::read(kDataDir); if (!j.is_null()) nslot::fail(kDataDir, j, "hand-over refused: " + why);
    }
    if (slot.candidate) boot::on_fatal = [] { std::string w; relaunch_app(w); };
    if (slot.candidate) nhttp::spawn([] {   // own thread: must work even when the engine or the main watchdog hangs
        const double t0 = nclock::mono_s();
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(env_ms("NATIVE_SLOT_POLL_MS", 2000)));
            Json j = nslot::read(kDataDir);
            if (j.is_null() || j["build"] != NATIVE_BUILD) continue;
            // a kept build that has run for a while starts its count again: only starts that end early use it up
            if (j["state"] == "good" && j["attempts"] != 0 && nclock::mono_s() - t0 > env_ms("NATIVE_SLOT_SETTLED_MS", 120000) / 1e3) { j["attempts"] = 0; nslot::write(kDataDir, j); }
            if (j["state"] != "trial") continue;
            if (nclock::mono_s() - t0 < double(j["confirm_s"].get<int64_t>())) continue;
            nslot::fail(kDataDir, j, "not confirmed in time");
            boot::line("slot not confirmed in time: back to the installed package");
            std::string w; relaunch_app(w); boot::line("slot relaunch failed: " + w); return;
        }
    }, 1u << 20);
#ifdef NATIVE_TEST_FAULT   // deliberately broken trial builds for proving recovery: 1 = crash after 20 s, 2 = never finishes starting
    if (slot.candidate && NATIVE_TEST_FAULT == 1) nhttp::spawn([] { std::this_thread::sleep_for(std::chrono::milliseconds(env_ms("NATIVE_FAULT_MS", 20000))); boot::line("deliberate test crash"); *(volatile int*)8 = 1; });
    if (slot.candidate && NATIVE_TEST_FAULT == 2) { boot::line("deliberate test hang"); for (;;) std::this_thread::sleep_for(std::chrono::seconds(1)); }
#endif
    // Hardware lesson: steady_clock did not tick on the console. Prove the app clock against the wall clock on every start (visible in boot.log).
    nhttp::spawn([] { double w0 = nclock::epoch_s(), m0 = nclock::mono_s(); std::this_thread::sleep_for(std::chrono::seconds(3));
                      char b[120]; snprintf(b, sizeof b, "clock_check wall_dt=%.2f app_clock_dt=%.2f (must match)", nclock::epoch_s() - w0, nclock::mono_s() - m0); boot::line(b); }, 1u << 20);
    try {
        NativeConfig cfg; cfg.data_dir = kDataDir; cfg.log_file = kDataDir + "/native.log";
        std::string err;
        if (!platform_init(err)) { boot::line("startup_failed " + err); return boot::finish(1); }
        boot::line("memory flex_free_mib=" + std::to_string(nflex::free_mib()) + " (0.1.13-flexprobe, before any model load)");
        boot::enter("config"); load_config(cfg);
        { std::string probe = kDataDir + "/.write-probe"; bool ok = write_file_atomic(probe, "ok\n"); boot::line(std::string("data_dir_writable=") + (ok ? "yes" : "no")); }
        Json trusted; { std::string t; if (read_file_small(trusted_path(), t)) trusted = Json::parse(t, nullptr, false); }
        if (trusted.is_discarded() || trusted.is_null()) { boot::line("startup_failed trusted-assets.json missing"); return boot::finish(1); }
        napi::Api* apip = nullptr;
        GarlicDeps deps; deps.cfg = &cfg; deps.trusted = trusted; deps.relaunch = [&](std::string& why) {
            nslot::asked_restart(kDataDir, NATIVE_BUILD);
            std::thread([] { std::this_thread::sleep_for(std::chrono::milliseconds(1500)); std::string w; relaunch_app(w); boot::line("relaunch failed: " + w); }).detach();
            (void)why; return true;   // the response is sent first; a failed relaunch is reported by the watchdog/journal
        };
        deps.log = [&](const std::string& lvl, const std::string& m) { if (apip) apip->log.add(lvl, m); };
        bool screen_on = false;
#ifdef __ORBIS__
        if (cfg.screen) { std::string why; boot::enter("screen"); screen_on = nvideo::open(why); boot::line(screen_on ? "screen ready" : "screen off: " + why); if (screen_on) cfg.screen_mb = nvideo::MIB; }
#endif
        auto backend = make_garlic_backend(deps);
        napi::Api api(*backend, cfg, kDataDir + "/config.local.json"); apip = &api;
        api.worker_inventory = [startup=cfg](const Json& t) { return nworker::inventory(startup, t); };
        api.restart_stage = [&](const std::string& sha, bool release) {
            NativeConfig selected;
            selected.data_dir = kDataDir;
            load_config(selected);
            const auto dir = kDataDir + "/stages/" + sha.substr(0, 24);
            if (selected.role != "stage" || selected.model_dirs.empty() || selected.model_dirs.front() != dir ||
                nassets::sha_bytes(nassets::read_file(dir + "/bundle.json", 65536)) != sha) return false;
            if (release) {
                const auto path = kDataDir + "/config.local.json";
                std::string raw;
                if (!read_file_small(path, raw)) return false;
                auto local = Json::parse(raw);
                local["autoload"] = false;
                local["role"] = "single";
                if (!write_file_atomic(path, local.dump(2))) return false;
            }
            std::thread([&api] {
                std::this_thread::sleep_for(std::chrono::milliseconds(1500));
                std::string why;
                relaunch_app(why);
                api.worker_restarting = false;
                boot::line("worker relaunch returned: " + why);
            }).detach();
            return true;
        };
        api.slot_status = [&slot] { Json j = nslot::read(kDataDir); return Json{{"build", NATIVE_BUILD}, {"running", slot.candidate ? "slot" : "package"}, {"slot", j}}; };
        api.slot_action = [&api](const Json& b, int& code) {
            const std::string act = b.value("action", std::string());
            nslot::Result res = act == "activate" ? nslot::activate(kDataDir, NATIVE_BUILD, b) : act == "confirm" ? nslot::confirm(kDataDir, NATIVE_BUILD)
                              : act == "rollback" ? nslot::rollback(kDataDir, b.value("reason", std::string("requested"))) : nslot::Result{400, "action must be activate, confirm or rollback"};
            code = res.status;
            if (res.restart) std::thread([] { std::this_thread::sleep_for(std::chrono::milliseconds(1500)); std::string w; relaunch_app(w); boot::line("slot relaunch failed: " + w); }).detach();
            api.log.add(res.error.empty() ? "INFO" : "WARN", "slot " + act + ": " + (res.error.empty() ? "ok" : res.error));
            return res.error.empty() ? Json{{"ok", true}, {"restarting", res.restart}} : Json{{"ok", false}, {"error", res.error}};
        };
        std::string ip;
        bool announce_ready = interface_id(ip, api.console_id);
        api.interface_ip = ip;
        if (cfg.role == "stage" && (!announce_ready || !start_stage(api, cfg.stage_port))) {
            boot::line("startup_failed stage identity or listener unavailable"); return boot::finish(1);
        }
        boot::enter("http_server");
        nhttp::Server* srv = nullptr; std::string serr; int used = 0;
        for (int p : {cfg.port, 11435, 8080, 18080}) {
            srv = new nhttp::Server(p, [&](const nhttp::Request& q, nhttp::Responder& r) { api.handle(q, r); });
            srv->on_event = [&](const std::string& m) { api.log.add("WARN", "http: " + m); };
            if (srv->start(serr)) { used = p; break; }
            boot::line("bind " + std::to_string(p) + " failed: " + serr); delete srv; srv = nullptr;
        }
        if (!srv) { boot::line("startup_failed no listening port"); return boot::finish(1); }
        api.net_stats = [srv] { auto t = srv->stats(); return Json{{"live_connections", t.live}, {"max_connections", t.max_conns}, {"accepted", t.accepted}, {"accept_errors", t.accept_errors}, {"last_accept_errno", t.last_accept_errno}, {"spawn_failures", t.spawn_failures}, {"rejected_too_many", t.rejected}}; };
        if (announce_ready) nhttp::spawn([&api, ip, used] { announce(api, ip, used); });
        boot::line("listening on port " + std::to_string(used));
        api.log.add("INFO", "NickLabs AI on Garlic LLM " NATIVE_BUILD " listening on " + std::to_string(used));
#ifdef __ORBIS__
        if (screen_on) nhttp::spawn([&] { try { nvideo::run(api, *backend, cfg); } catch (const std::exception& e) { api.log.add("WARN", std::string("screen off: ") + e.what()); } catch (...) { api.log.add("WARN", "screen off: unknown error"); } });
#else
        (void)screen_on;
#endif
        // Desired model: persisted selection (swap/release) > config default > first discovered.
        nhttp::spawn([&] { try {
            boot::crumb("autoload thread");
            Json st; { std::string t; if (read_file_small(cfg.data_dir + "/state.json", t)) st = Json::parse(t, nullptr, false); }
            if (!st.is_object()) st = Json::object();
            std::string want = st.contains("desired_model") ? st["desired_model"].get<std::string>() : cfg.default_model;
            if (!cfg.autoload || (st.contains("desired_model") && want.empty())) { api.log.add("INFO", "idle: no model loaded at startup"); return; }
            if (want.empty()) { auto ms = backend->discover(); if (ms.empty()) { api.log.add("ERROR", "no model bundles found in model_dirs"); return; } want = ms[0].name; }
            api.log.add("INFO", "autoload " + want);
            if (!api.preload(want)) {   // the persisted choice failed (invalid bundle, memory...): fall back to the last model that worked
                std::string good = st.contains("last_good_model") && st["last_good_model"].is_string() ? st["last_good_model"].get<std::string>() : "";
                if (!good.empty() && good != want) { api.log.add("WARN", "falling back to last known-good model " + good); api.preload(good); }
            }
        } catch (const std::exception& e) { boot::line(std::string("autoload thread exception: ") + e.what()); } catch (...) { boot::line("autoload thread: unknown exception"); } }, 16u << 20);   // explicit large stack (the Worker hashed on the main thread)
        // Watchdog: a fenced GPU (uncertain completion) is only recoverable by relaunching the process.
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(env_ms("NATIVE_WATCHDOG_MS", 5000)));
            Json t = backend->telemetry();
            if (t.value("gpu_fenced", false) && !t.value("restarting", false) && cfg.auto_recover) {
                Json st; { std::string x; if (read_file_small(cfg.data_dir + "/state.json", x)) st = Json::parse(x, nullptr, false); }
                if (!st.is_object()) st = Json::object();
                int n = st.value("restarts_since_ok", 0);
                if (n >= 3) { static bool said = false; if (!said) { said = true; api.log.add("ERROR", "GPU fenced and 3 automatic relaunches already failed: manual action required"); } continue; }
                st["restarts_since_ok"] = n + 1; write_file_atomic(cfg.data_dir + "/state.json", st.dump(2));
                api.log.add("ERROR", "GPU fenced (" + t.value("fence_reason", std::string("?")) + "): automatic relaunch " + std::to_string(n + 1) + "/3");
                std::string w; relaunch_app(w); api.log.add("ERROR", "automatic relaunch failed: " + w);
                std::this_thread::sleep_for(std::chrono::milliseconds(env_ms("NATIVE_RELAUNCH_BACKOFF_MS", 60000)));
            }
        }
    } catch (const std::exception& e) { boot::line(std::string("startup_exception ") + e.what()); }
    catch (...) { boot::line("startup_exception unknown"); }
    return boot::finish(1);
}
