// Host test of chat/engine_parkout.inc, the engine's side of the API's copies in files (engine_park_runs), on a small
// engine laid out in host memory: 8 layers, 6 of them Gated DeltaNet, 2 full attention (as the 27B: one of them
// windowed; as the 9B: none). Every check runs for both shapes.
//  - the runs are the state's pieces in engine_park_save's order (each DeltaNet layer's conv state and state, the MTP
//    head's carry when it is on, each windowed layer's ring), every byte of them once and nothing else; COUNT gives
//    their size;
//  - through the real files (chat/conv_disk.c): written out, the memory wiped, read back: the same bytes, and the
//    memory around them untouched;
//  - a slot stands while nothing writes before its positions (park_out_touch, from engine_kv_touch): a write at or
//    past them keeps it, one before them drops it, and then the state is not written back at all; another length, or
//    the MTP head's carry on where it was off (or the other way round), is refused the same way; the two slots are
//    apart;
//  - refused while the model's memory is lent to the dictation, or the MTP head's is not back from it; refused for a
//    model without the state (not Qwen3.5).
// Build and run (from the repository's root):
//   zig cc -std=gnu99 -Wall -Wextra -g -O1 -fsanitize=undefined -I chat tests/engine_park_test.c chat/conv_disk.c
//   -o build/engine_park_test.exe && build/engine_park_test.exe build
// The argument is a scratch folder for the file (a few KiB, removed at the end).
#define GARLIC_SPEC 1
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine.h"

static int checks, fails;
#define CHECK(c)                                                                \
    do {                                                                        \
        checks++;                                                               \
        if (!(c)) fails++, printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
    } while (0)

// ---- what engine.c has before the include -------------------------------------------------------------------------
static int gate_says, gate_calls;   // asr27_gate: 0, or -1 (the memory is lent)
static int asr27_gate(Engine* e) {
    (void)e;
    gate_calls++;
    return gate_says;
}
#define HIDDEN 64
static uint8_t carry_mem[HIDDEN * 4 + 64];
static int carry_on;
uint64_t spec_carry(void) { return carry_on ? (uint64_t)(uintptr_t)carry_mem : 0; }
static uint64_t t27_ring_bytes(const Engine* e, uint64_t* kbytes) {   // (engine_t27.inc's)
    uint64_t k = (uint64_t)e->n_kv * e->win_ring * (e->head_dim * e->kv_kbits / 8 + 4);
    uint64_t v = (uint64_t)e->n_kv * e->win_ring * (e->head_dim * e->kv_vbits / 8 + 4);
    if (kbytes) *kbytes = k;
    return k + v;
}
#include "engine_parkout.inc"

// ---- the small engine ---------------------------------------------------------------------------------------------
#define LAYERS 8
#define GUARD 64   // bytes after every piece that no run may touch
static Engine eng;
static uint64_t kc[LAYERS], vc[LAYERS];
static uint8_t* piece[2 * LAYERS + 1];   // every piece's memory (with its guard), and its size
static uint64_t piece_n[2 * LAYERS + 1];
static int pieces, piece_out[2 * LAYERS + 1];   // (piece_out: part of the state; the wiping test leaves the others)

static uint8_t* alloc_piece(uint64_t n, int part) {
    uint8_t* p = malloc(n + GUARD);
    piece[pieces] = p, piece_n[pieces] = n, piece_out[pieces++] = part;
    return p;
}

static void engine_make(int t27) {
    memset(&eng, 0, sizeof(eng));
    pieces = 0;
    eng.qwen35 = 1, eng.t27 = t27, eng.max_seq = 32768, eng.n_layers = LAYERS, eng.hidden = HIDDEN;
    eng.full_mask = 1u << 3 | 1u << 7, eng.win = t27 ? 16 : 0, eng.win_ring = 80, eng.win_layers = t27 ? 1u << 3 : 0;
    eng.n_kv = 2, eng.head_dim = 16, eng.kv_kbits = 4, eng.kv_vbits = 3;
    eng.conv_n = 10, eng.state_bytes = 1000;
    eng.kc = kc, eng.vc = vc;
    for (int i = 0; i < LAYERS; i++) {
        if (eng.full_mask >> i & 1) {   // (the cache: the windowed layer's ring is the part kept; the other one's none)
            int win = eng.win_layers >> i & 1;
            kc[i] = (uint64_t)(uintptr_t)alloc_piece(win ? t27_ring_bytes(&eng, NULL) : 3000, win);
            continue;
        }
        kc[i] = (uint64_t)(uintptr_t)alloc_piece(eng.conv_n * 12, 1);
        vc[i] = (uint64_t)(uintptr_t)alloc_piece(eng.state_bytes, 1);
    }
    piece[pieces] = carry_mem, piece_n[pieces] = HIDDEN * 4, piece_out[pieces++] = 1;
}

static void fill(int salt) {   // every piece and its guard: bytes of its own
    for (int p = 0; p < pieces; p++)
        for (uint64_t b = 0; b < piece_n[p] + GUARD; b++) piece[p][b] = (uint8_t)(b * 7 + p * 31 + salt);
}
// The state's pieces as fill(salt) left them (salt -1: not looked at); their guards, and the pieces that are not part
// of the state, as fill(guard) did
static int same_as(int salt, int guard, int with_carry) {
    for (int p = 0; p < pieces; p++) {
        int is_carry = piece[p] == carry_mem;
        for (uint64_t b = 0; b < piece_n[p] + GUARD; b++) {
            int body = b < piece_n[p] && piece_out[p];
            if (body && (salt < 0 || (is_carry && !with_carry))) continue;
            if (piece[p][b] != (uint8_t)(b * 7 + p * 31 + (body ? salt : guard))) return 0;
        }
    }
    return 1;
}
static void wipe(void) {   // the state's pieces' bodies only
    for (int p = 0; p < pieces; p++)
        if (piece_out[p]) memset(piece[p], 0xEE, piece_n[p]);
}
static int wiped(int with_carry) {
    for (int p = 0; p < pieces; p++) {
        if (!piece_out[p] || (piece[p] == carry_mem && !with_carry)) continue;
        for (uint64_t b = 0; b < piece_n[p]; b++)
            if (piece[p][b] != 0xEE) return 0;
    }
    return 1;
}

// ---- the runs, recorded ---------------------------------------------------------------------------------------------
static struct {
    uintptr_t at;
    uint64_t n;
} rec[64];
static int recs;
static int record(void* io, void* addr, uint64_t n) {
    (void)io;
    if (recs < 64) rec[recs].at = (uintptr_t)addr, rec[recs].n = n;
    recs++;
    return 0;
}
static int runs_called;
static int count_calls(void* io, void* addr, uint64_t n) {
    (void)io, (void)addr, (void)n;
    runs_called++;
    return 0;
}

// The runs must be these, in this order
static int runs_are_the_state(int with_carry) {
    int k = 0;
    for (int i = 0; i < LAYERS; i++) {
        if (eng.full_mask >> i & 1) continue;
        if (k + 2 > recs || rec[k].at != kc[i] || rec[k].n != eng.conv_n * 12) return 0;
        if (rec[k + 1].at != vc[i] || rec[k + 1].n != eng.state_bytes) return 0;
        k += 2;
    }
    if (with_carry) {
        if (k >= recs || rec[k].at != (uintptr_t)carry_mem || rec[k].n != HIDDEN * 4) return 0;
        k++;
    }
    for (int i = 0; i < LAYERS; i++) {
        if (!(eng.win_layers >> i & 1)) continue;
        if (k >= recs || rec[k].at != kc[i] || rec[k].n != t27_ring_bytes(&eng, NULL)) return 0;
        k++;
    }
    return k == recs;
}

static uint64_t state_bytes(int with_carry) {
    return 6 * (eng.conv_n * 12 + eng.state_bytes) + (with_carry ? HIDDEN * 4 : 0) +
           (eng.win ? t27_ring_bytes(&eng, NULL) : 0);
}

// ---- through the files ----------------------------------------------------------------------------------------------
typedef struct {
    int slot, n, how;
} Park;
static int park_runs(void* user, int act, ConvRunFn run, void* arg) {
    const Park* p = user;
    return engine_park_runs(&eng, p->slot, p->n, act ? p->how : ENGINE_PARK_COUNT, run, arg);
}
static char path[2][400];
static int out(int slot, int n, uint64_t key) {
    Park p = {slot, n, ENGINE_PARK_OUT};
    uint64_t bytes = 0;
    int r = conv_blob_save(path[slot], key, 1ll << 40, 0, park_runs, &p, &bytes);
    return r ? r : bytes == state_bytes(carry_on) ? 0 : 99;
}
static int in(int slot, int n, uint64_t key) {
    Park p = {slot, n, ENGINE_PARK_IN};
    uint64_t bytes = 0;
    return conv_blob_load(path[slot], key, park_runs, &p, &bytes);
}

static void test_shape(int t27) {
    engine_make(t27);

    // the runs: the state's pieces, once each, in order; with the carry too when the MTP head is on
    for (carry_on = 0; carry_on <= 1; carry_on++) {
        for (int how = ENGINE_PARK_OUT; how <= ENGINE_PARK_COUNT; how++) {
            recs = 0;
            CHECK(engine_park_runs(&eng, 0, 100, how, record, NULL) == 0 && runs_are_the_state(carry_on));
        }
        recs = 0;   // (IN: the slot was just written out, with this carry)
        CHECK(engine_park_runs(&eng, 0, 100, ENGINE_PARK_IN, record, NULL) == 0 && runs_are_the_state(carry_on));
    }

    // out, wiped, back: the same bytes, nothing around them touched
    for (carry_on = 0; carry_on <= 1; carry_on++) {
        fill(5);
        CHECK(out(0, 1234, 77) == 0 && eng.park_out_n[0] == 1234);
        wipe();
        CHECK(in(0, 1234, 77) == 0 && same_as(5, 5, carry_on));
        wipe();   // (another key: not read)
        CHECK(in(0, 1234, 78) != 0 && wiped(carry_on) && same_as(-1, 5, carry_on));
    }

    // a write at or past the slot's positions keeps it; one before them drops it, and nothing is written back
    carry_on = 0;
    fill(9);
    CHECK(out(0, 500, 1) == 0);
    park_out_touch(&eng, 500);
    park_out_touch(&eng, 9000);
    CHECK(eng.park_out_n[0] == 500);
    wipe();
    CHECK(in(0, 500, 1) == 0 && same_as(9, 9, 0));
    park_out_touch(&eng, 499);
    CHECK(eng.park_out_n[0] == 0);
    wipe();
    runs_called = 0;
    CHECK(engine_park_runs(&eng, 0, 500, ENGINE_PARK_IN, count_calls, NULL) == -1 && runs_called == 0);
    CHECK(in(0, 500, 1) != 0 && wiped(0));

    // another length; the carry turned on since, or off: refused, nothing written back
    fill(3);
    CHECK(out(0, 700, 2) == 0);
    runs_called = 0;
    CHECK(engine_park_runs(&eng, 0, 701, ENGINE_PARK_IN, count_calls, NULL) == -1);
    CHECK(engine_park_runs(&eng, 0, 699, ENGINE_PARK_IN, count_calls, NULL) == -1 && runs_called == 0);
    carry_on = 1;
    CHECK(engine_park_runs(&eng, 0, 700, ENGINE_PARK_IN, count_calls, NULL) == -1 && runs_called == 0);
    CHECK(out(1, 700, 3) == 0);   // (slot 1 with the carry)
    carry_on = 0;
    CHECK(engine_park_runs(&eng, 1, 700, ENGINE_PARK_IN, count_calls, NULL) == -1 && runs_called == 0);
    CHECK(engine_park_runs(&eng, 0, 700, ENGINE_PARK_IN, count_calls, NULL) == 0 && runs_called > 0);

    // the two slots: apart, each dropped by its own positions only
    fill(4);
    CHECK(out(0, 100, 10) == 0);
    fill(6);
    CHECK(out(1, 200, 11) == 0);
    park_out_touch(&eng, 150);
    CHECK(eng.park_out_n[0] == 100 && eng.park_out_n[1] == 0);
    wipe();
    CHECK(in(1, 200, 11) != 0 && wiped(0));
    CHECK(in(0, 100, 10) == 0 && same_as(4, 6, 0));
    CHECK(out(1, 300, 12) == 0);   // (writing one slot leaves the other)
    CHECK(eng.park_out_n[0] == 100 && eng.park_out_n[1] == 300);
    CHECK(engine_park_runs(&eng, 2, 100, ENGINE_PARK_OUT, record, NULL) == -1);   // (no third slot)
    CHECK(engine_park_runs(&eng, -1, 100, ENGINE_PARK_OUT, record, NULL) == -1);

    // the dictation: refused while the memory is lent (as engine_run), or while the MTP head's is not back; a slot
    // written out before stays
    eng.a27_state = 1, gate_says = -1, gate_calls = 0;
    runs_called = 0;
    CHECK(engine_park_runs(&eng, 0, 100, ENGINE_PARK_IN, count_calls, NULL) == -1 && gate_calls == 1);
    CHECK(engine_park_runs(&eng, 0, 100, ENGINE_PARK_OUT, count_calls, NULL) == -1 && runs_called == 0);
    CHECK(eng.park_out_n[0] == 100);
    eng.a27_state = 0, gate_says = 0;
    eng.a27_head = 1;
    CHECK(engine_park_runs(&eng, 0, 100, ENGINE_PARK_IN, count_calls, NULL) == -1 && runs_called == 0);
    eng.a27_head = 0;
    CHECK(engine_park_runs(&eng, 0, 100, ENGINE_PARK_IN, count_calls, NULL) == 0 && runs_called > 0);

    // not Qwen3.5, past the context, nothing: refused
    CHECK(engine_park_runs(&eng, 0, 0, ENGINE_PARK_OUT, record, NULL) == -1);
    CHECK(engine_park_runs(&eng, 0, 32769, ENGINE_PARK_OUT, record, NULL) == -1);
    eng.qwen35 = 0;
    CHECK(engine_park_runs(&eng, 0, 100, ENGINE_PARK_IN, record, NULL) == -1);
    CHECK(engine_park_runs(&eng, 0, 100, ENGINE_PARK_OUT, record, NULL) == -1);
    eng.qwen35 = 1;

    for (int s = 0; s < 2; s++) remove(path[s]);
    for (int p = 0; p < pieces; p++)
        if (piece[p] != carry_mem) free(piece[p]);
}

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : "build";
    for (int s = 0; s < 2; s++) snprintf(path[s], sizeof(path[s]), "%s/engine_park_test_%d", dir, s);
    test_shape(1);   // (the 27B)
    test_shape(0);   // (the 9B)
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
