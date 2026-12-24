// The recurrent states between GPU memory and ordinary memory, by the CPU (engine_state_host). GPU memory is write
// combined: reading it 16 bytes at a time with a streaming load is many times faster than memcpy.
#ifndef CHAT_STATE_HOST_H
#define CHAT_STATE_HOST_H
#include <stdint.h>
#include <string.h>
typedef long long state_v2 __attribute__((vector_size(16)));
static void state_host_copy(uint8_t* gpu, uint8_t* host, uint64_t n, int save) {
    if (!save) {
        memcpy(gpu, host, n);
        __asm__ volatile("sfence" ::: "memory");
        return;
    }
    uint64_t i = 0;
    __asm__ volatile("mfence" ::: "memory");
    if (((uintptr_t)gpu & 15) == 0) {
        for (; i + 16 <= n; i += 16) {
            state_v2 v;
            __asm__("movntdqa %1, %0" : "=x"(v) : "m"(*(const state_v2*)(gpu + i)));
            memcpy(host + i, &v, 16);
        }
    }
    memcpy(host + i, gpu + i, n - i);
}
#endif
