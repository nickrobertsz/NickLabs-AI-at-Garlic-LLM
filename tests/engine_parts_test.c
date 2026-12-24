// Host test of chat/engine_parts.inc, how long a submission of the prompt may run:
//  - before any time is known a batch goes whole, and token by token one token goes first;
//  - with a time per token and layer, the parts of a batch cover every layer once, in order, each with at most
//    PART_S seconds of the base console's work (a single layer if even one is more), in whole groups of four layers
//    but the last; a batch that fits goes whole;
//  - Neo mode and a Pro with Pro mode off count their seconds 2.3 and 1.14 times;
//  - of the next batch's rows, the parts read each a share and all of them by the last part, never fewer than before;
//  - token by token, as many tokens as fit, never more than STEPS_PER_SUBMIT nor fewer than one.
// Build and run (from the repository's root):
//   zig cc -std=gnu99 -Wall -Wextra -g -O1 -fsanitize=undefined -I chat tests/engine_parts_test.c
//   -o build/engine_parts_test.exe && build/engine_parts_test.exe
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "engine.h"

int eng_lean;
#define STEPS_PER_SUBMIT (eng_lean ? 16 : 40)
#include "engine_parts.inc"

static int checks, fails;
#define CHECK(c)                                                                \
    do {                                                                        \
        checks++;                                                               \
        if (!(c)) fails++, printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
    } while (0)

static Engine eng;

// one batch of k tokens over n layers at tl seconds a token and layer: the parts' sizes, and whether they hold
static int plan(uint32_t k, uint32_t n, double tl, uint32_t* sizes) {
    int parts = 0;
    for (uint32_t l0 = 0, l1; l0 < n; l0 = l1) {
        uint32_t L = part_layers(&eng, k, n - l0);
        CHECK(L >= 1 && L <= n - l0);
        if (L < 1) return parts;
        l1 = l0 + L;
        sizes[parts++] = L;
        double work = k * L * tl * (eng.neo ? 2.3 : eng.neo_hw ? 1.14 : 1.0);   // (the base console's seconds)
        if (tl > 0.0) CHECK(work <= PART_S + 1e-9 || L == 1);
        if (L > 1 && l1 < n && tl > 0.0) CHECK(L % 4 == 0 || L < 4);
    }
    return parts;
}

int main(void) {
    uint32_t sizes[64];
    // not timed yet: whole
    memset(&eng, 0, sizeof eng);
    CHECK(plan(8, 64, 0.0, sizes) == 1 && sizes[0] == 64);
    CHECK(steps_per(&eng) == 1);

    // the 27B on the base console: about 0.47 ms a token and layer (1.33 s for 44 tokens over 64 layers)
    eng.part_tl = 0.47e-3;
    int p = plan(36, 64, eng.part_tl, sizes);   // 1.08 s whole: three parts
    CHECK(p == 3 && sizes[0] == 28 && sizes[1] == 28 && sizes[2] == 8);
    p = plan(64, 64, eng.part_tl, sizes);   // about 1.9 s whole: 16 layers a part
    CHECK(p == 4 && sizes[0] == 16 && sizes[3] == 16);
    p = plan(8, 64, eng.part_tl, sizes);    // 0.24 s: whole
    CHECK(p == 1 && sizes[0] == 64);
    eng.part_tl = 0.47e-3 * 1.5;            // a long context's slower layers
    p = plan(64, 64, eng.part_tl, sizes);
    CHECK(p == 8 && sizes[0] == 8);         // (11.1 fit: 8 layers, groups of four)
    eng.part_tl = 0.05;                     // one layer alone over the limit: one layer a part
    p = plan(64, 64, eng.part_tl, sizes);
    CHECK(p == 64 && sizes[0] == 1);
    eng.part_tl = 2.0e-3;                   // 3.9 layers fit: three, not rounded down to none
    p = plan(64, 64, eng.part_tl, sizes);
    CHECK(sizes[0] == 3);

    // the 9B (32 layers) at about a third of the 27B's time a token: the base console's batch of 32 goes whole
    eng.part_tl = 0.47e-3 * 64 / 32 / 3;
    CHECK(plan(32, 32, eng.part_tl, sizes) == 1);

    // a Pro: the same measured time counts 2.3 times in Neo mode, 1.14 with Pro mode off
    eng.part_tl = 0.47e-3 / 2.3;            // (Neo's own seconds for the base's 0.47 ms)
    eng.neo = eng.neo_hw = 1;
    p = plan(64, 64, eng.part_tl, sizes);
    CHECK(p == 4 && sizes[0] == 16);        // (the same parts as the base for the same work)
    eng.neo = 0;
    eng.part_tl = 0.47e-3 / 1.14;
    p = plan(64, 64, eng.part_tl, sizes);
    CHECK(p == 4 && sizes[0] == 16);
    eng.neo_hw = 0;

    // the next batch's rows: a share with each part, all of them with the last, never fewer than before
    for (int k1 = 0; k1 <= 64; k1++) {
        int before = 0;
        for (uint32_t l1 = 1; l1 <= 64; l1++) {
            int r = part_rows(k1, l1, 64);
            CHECK(r >= before && r <= k1);
            before = r;
        }
        CHECK(part_rows(k1, 64, 64) == k1);
        CHECK(part_rows(k1, 16, 64) == k1 / 4);
    }

    // token by token: as many as fit, between one and STEPS_PER_SUBMIT
    eng.step_s = 0.12;                      // (the 27B's token on the base console: four a submission)
    CHECK(steps_per(&eng) == 4);
    eng.step_s = 1e-4;
    CHECK(steps_per(&eng) == 40);
    eng_lean = 1;
    CHECK(steps_per(&eng) == 16);
    eng.step_s = 0.9;
    CHECK(steps_per(&eng) == 1);
    eng.neo = eng.neo_hw = 1, eng.step_s = 0.06;   // (Neo: 0.217 s of its own a submission)
    CHECK(steps_per(&eng) == 3);

    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
