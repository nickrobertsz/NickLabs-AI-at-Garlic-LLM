// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "nassets.hpp"
#include "nconfig.hpp"
#include "nflex.hpp"
#include <sys/statvfs.h>
#ifdef __ORBIS__
#include <orbis/libkernel.h>
#endif

namespace nworker {
inline uint64_t idle_arena_mib(int margin) {
#ifdef __ORBIS__
    off_t address = 0;
    size_t bytes = 0;
    // OpenOrbis declares the two output pointer arguments as machine words.
    if (sceKernelAvailableDirectMemorySize(0, sceKernelGetDirectMemorySize(), 2u << 20,
                                           reinterpret_cast<off_t>(&address),
                                           reinterpret_cast<size_t>(&bytes))) return 0;
    auto mib = (bytes >> 20) & ~size_t(31);
    return mib > size_t(margin) ? mib - margin : 0;
#else
    (void)margin;
    return 4448;  // host app uses the campaign fixture arena
#endif
}

inline Json inventory(const NativeConfig& startup, const Json& telemetry) {
    const auto& root = startup.data_dir;
    struct statvfs fs{};
    Json worker;
    if (statvfs(root.c_str(), &fs)) return nullptr;
    worker["free_disk_bytes"] = uint64_t(fs.f_bavail) * fs.f_frsize;
    uint64_t arena = telemetry.value("gpu_reserved_bytes", uint64_t(0)) >> 20;
    worker["arena_mib"] = arena ? arena : idle_arena_mib(startup.margin_mb);
    worker["free_arena_mib"] = arena ? telemetry.value("free_arena_mib", uint64_t(0)) : worker["arena_mib"].get<uint64_t>();
    worker["active_sha256"] = telemetry.value("active_sha256", std::string());
    worker["flex_free_mib"] = nflex::free_mib();   // 0.1.13-flexprobe
    Json hashes = Json::array();
    std::string raw;
    if (read_file_small(root + "/models.json", raw)) {
        auto reg = Json::parse(raw, nullptr, false);
        if (reg.is_object() && reg.contains("bundles") && reg["bundles"].is_array()) {
            const std::string prefix = root + "/stages/";
            for (const auto& path : reg["bundles"]) {
                if (!path.is_string()) continue;
                const auto dir = path.get<std::string>();
                if (dir.size() != prefix.size() + 24 || dir.compare(0, prefix.size(), prefix) ||
                    dir.find_first_not_of("0123456789abcdef", prefix.size()) != std::string::npos) continue;
                try {
                    auto sha = nassets::sha_bytes(nassets::read_file(dir + "/bundle.json", 65536));
                    if (sha.substr(0, 24) == dir.substr(prefix.size())) hashes.push_back(sha);
                } catch (const AssetError&) { /* FTP can be replacing an incomplete partition. */ }
            }
        }
    }
    worker["cached_partitions"] = std::move(hashes);
    return worker;
}
}
