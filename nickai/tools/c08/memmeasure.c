// C08 host memory measurement: the REAL Garlic engine allocation path on Nobara, no GPU.
// Mirrors the console as logged by NLW07 (direct memory 4608 MiB: 4608 fails, 4576 maps; margin 128 MiB)
// and garlic_backend.cpp's order: engine_init -> spec_init -> spec_load into [next, mem_size).
// Only gpu_selftest is bypassed (sed'ed copy). GPU submissions are accepted but never execute,
// so this measures layout/allocation only - no claim about kernels or inference.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <stdint.h>
#include <sys/types.h>

static unsigned long long g_direct_mib = 4608, g_max_alloc_mib = 4576;
size_t sceKernelGetDirectMemorySize(void) { return (size_t)g_direct_mib << 20; }
int sceKernelAllocateDirectMemory(off_t a, off_t b, size_t len, size_t al, int t, off_t* off) {
    (void)a; (void)b; (void)al; (void)t;
    if (len > ((size_t)g_max_alloc_mib << 20)) return (int)0x80020023;
    *off = 0; return 0;
}
int sceKernelMapDirectMemory(void** addr, size_t len, int p, int f, off_t o, size_t al) {
    (void)p; (void)f; (void)o; (void)al;
    void* m = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) return -1;
    *addr = m; return 0;
}
int sceKernelReleaseDirectMemory(off_t o, size_t l) { (void)o; (void)l; return 0; }
int sceKernelMunmap(void* a, size_t l) { munmap(a, l); return 0; }
uint64_t sceKernelGetTscFrequency(void) { return 1000000000ull; }
uint64_t sceKernelReadTsc(void) { static uint64_t t; return t += 1000; }
int sceKernelUsleep(unsigned u) { (void)u; return 0; }
int sceKernelDebugOutText(int ch, const char* fmt, ...) {
    (void)ch; va_list ap; va_start(ap, fmt); fputs("[engine] ", stderr); vfprintf(stderr, fmt, ap); va_end(ap); return 0;
}
int32_t sceKernelReserveVirtualRange(void** a, size_t l, int32_t f, size_t al) { (void)a; (void)l; (void)f; (void)al; return -1; }
int sceKernelAvailableFlexibleMemorySize(size_t* n) { *n = 0; return -1; }
int sceKernelMapFlexibleMemory(void** a, size_t l, int p, int f) { (void)a; (void)l; (void)p; (void)f; return -1; }
int sceGnmDrawInitDefaultHardwareState350(uint32_t* p, uint32_t n) { memset(p, 0, n * 4); return 256; }
int sceGnmSubmitCommandBuffers(uint32_t c, void** a, uint32_t* b, void** d, uint32_t* e) {
    (void)c; (void)a; (void)b; (void)d; (void)e; return 0;
}
int sceGnmSubmitDone(void) { return 0; }

const char* worker_bundle_root = "";
void worker_engine_event(const char* ev, int rc) { fprintf(stderr, "[event] %s rc=%d\n", ev, rc); }
void worker_memory_event(const char* ev, int rc, uint64_t n) { fprintf(stderr, "[mem] %s rc=%d %.1f MiB\n", ev, rc, (double)n / 1048576.0); }
void worker_submit_begin(void) {}
void worker_submit_result(int rc) { (void)rc; }
void worker_gpu_fatal(void) { fprintf(stderr, "GPUFATAL (host: no GPU)\n"); exit(4); }
void say(const char* fmt, ...) { va_list ap; va_start(ap, fmt); fputs("[say] ", stderr); vfprintf(stderr, fmt, ap); fputc('\n', stderr); va_end(ap); }
void worker_memory_fatal(void) { fprintf(stderr, "MEMFATAL: gpu_alloc exceeded the reserved arena\n"); exit(3); }

#include "engine_copy.c"   // sed'ed copy of native-app/build/engine/engine.c (selftest bypassed)

#define MIB(x) ((double)(x) / 1048576.0)
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: memmeasure <bundle dir> [margin_mib]\n"); return 2; }
    static Engine e;
    worker_bundle_root = argv[1];
    eng_margin_mb = argc > 2 ? atoi(argv[2]) : 128;
    eng_tail_mb = 256;  // room for MTP as in garlic_backend.cpp
    eng_ctx_blocks = argc > 3 ? atoi(argv[3]) : 2;
    if (engine_init(&e, argv[1], NULL, NULL)) { fprintf(stderr, "engine_init failed\n"); return 1; }
    uint64_t after_init = e.next;
    printf("ctx_blocks_wanted %d kernels_nblk %d in_use %d\n", eng_ctx_blocks, g_tq_nblk, g_nb);
    printf("arena_mib %.1f\nafter_engine_init_mib %.1f\nweights_mib %.1f\nmax_seq %u\ntq %d tq16 %d\n",
           MIB(e.mem_size), MIB(after_init), MIB(e.weights_size), e.max_seq, e.tq, e.tq16);
    if (spec_init(&e, argv[1])) { printf("spec_init failed (no MTP)\nfree_after_init_mib %.1f\n", MIB(e.mem_size - after_init)); return 0; }
    uint64_t off = (e.next + 255) & ~255ull;
    uint64_t need = spec_layout(&e, (uint64_t)(uintptr_t)(e.mem + off));
    printf("mtp_need_mib %.1f\nfree_after_mtp_mib %.1f\n", MIB(need), MIB(e.mem_size - off - need));
    return 0;
}
