"""The prompt's ternary product by masked sums of absolute differences (shaders/tern.h TERN_MSAD, tern_msad.cl) as
compiled for the console (gfx701), run in the emulator (pc/gcn_emu.py, which knows v_msad_u8): tern_xu's relayout
against numpy; exact integer sums (scales and dx 1) against numpy for 8, 12 and 16 tokens a pass, with one tile, two
groups of 32 tiles, two groups of tokens and split-K 2 and 3; and the bits of every split part against today's table
kernel (TERN_MVN) on the same data. pc/tern_msad.py --wide does the same with the 27B's widths (slow).

Run (from the repository's root): python tests/tern_msad_emu_test.py     (GARLIC_TOOLCHAIN = the folder with zig/)
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc"))
import tern_msad as tm  # noqa: E402

rng = np.random.default_rng(5)
fails = checks = 0


def ok(cond, what, t0):
    global fails, checks
    checks += 1
    print(f"  {'ok  ' if cond else 'FAIL'} {what}   ({time.time() - t0:.0f} s)", flush=True)
    if not cond:
        fails += 1


asm = tm.compile_asm()
for T in (8, 12, 16):
    t0 = time.time()
    x8 = rng.integers(-127, 128, (2 * T, 512)).astype(np.int8)
    dx = rng.standard_normal((2 * T, 4)).astype(np.float32)
    xu, dxu = tm.run_xu(asm, x8, dx, T)
    wx, wd = tm.relayout(x8, dx, T)
    ok(np.array_equal(xu, wx.reshape(-1)) and np.array_equal(dxu.view(np.uint32), wd.reshape(-1).view(np.uint32)),
       f"tern_xu, {T} tokens a group, 2 groups", t0)

cases = [("tmv_t13_m8_w4_s4", 101, 512, 1, 2), ("tmv_t13_m12_w8_s4", 33 * 64 + 5, 512, 1, 1),
         ("tmv_t13_m16_w4_s4", 165, 1024, 2, 1), ("tmv_t13_m12_w4_s4", 165, 1536, 3, 1)]
for name, M, K, split, ntg in cases:
    t0 = time.time()
    ok(tm.exact_case(asm, name, rng, M, K, split, ntg), f"{name} exact: {M} x {K}, split {split}, {ntg} token group(s)",
       t0)

for name, M, K, split in [("tmv_t13_m16_w4_s4", 165, 1024, 1), ("tmv_t13_m8_w4_s4", 165, 1536, 3)]:
    t0 = time.time()
    d, n = tm.bits_case(asm, name, rng, M, K, split)
    ok(d == 0, f"{name} bits against {tm.TODAY[4]}: {M} x {K}, split {split}: {d} of {n} differ", t0)

print(f"{checks - fails}/{checks} passed")
sys.exit(1 if fails else 0)
