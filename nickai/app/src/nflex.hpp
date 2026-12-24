// SPDX-License-Identifier: GPL-3.0-or-later
// 0.1.13-flexprobe: report the app's free FLEXIBLE memory (the system-RAM pool outside the 4.5 GiB direct-memory arena).
// Read-only measurement: nothing is allocated here.
#pragma once
#include <cstddef>
#include <cstdint>
#ifdef __ORBIS__
#include <orbis/libkernel.h>
#endif

namespace nflex {
inline uint64_t free_mib() {
#ifdef __ORBIS__
    size_t avail = 0;   // OpenOrbis declares the output pointer as a size_t: call through the real signature (as engine.c does)
    if (((int32_t(*)(size_t*))sceKernelAvailableFlexibleMemorySize)(&avail)) return 0;
    return uint64_t(avail) >> 20;
#else
    return 0;   // host build: no flexible memory pool
#endif
}
}  // namespace nflex
