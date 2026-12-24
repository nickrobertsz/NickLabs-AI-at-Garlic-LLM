// A study: the 27B's ternary product for the prompt's batches by masked sums of absolute differences (tern.h
// TERN_MSAD), next to the table kernels the engine uses today for 4 and 6 tokens (pc/tern_msad.py compiles this,
// counts and runs it in the emulator). Names: tmv_t13_m<tokens>_w<waves>_s4 (T tokens a pass).
#include "tern.h"

// today's (q27.cl: n6 w16 c2 for split <= 2, n4 w8 c1 for split 3..6)
TERN_MVN(tmv_t13_n6_w16_r1_c2_s4, 81, 6, 16, 1, 2, 4)
TERN_MVN(tmv_t13_n4_w8_r1_c1_s4, 81, 4, 8, 1, 1, 4)

TERN_MSAD(tmv_t13_m8_w4_s4, 8, 4, 4)
TERN_MSAD(tmv_t13_m8_w8_s4, 8, 8, 4)
TERN_MSAD(tmv_t13_m12_w4_s4, 12, 4, 4)
TERN_MSAD(tmv_t13_m12_w8_s4, 12, 8, 4)
TERN_MSAD(tmv_t13_m16_w4_s4, 16, 4, 4)
TERN_MSAD(tmv_t13_m16_w8_s4, 16, 8, 4)

TERN_XU(tern_xu)
