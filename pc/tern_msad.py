"""A study: the 27B's ternary product for the prompt's batches by masked sums of absolute differences (shaders/tern.h
TERN_MSAD, tern_msad.cl), next to the table kernels the engine uses today for 4 and 6 tokens.

Compiles shaders/tern_msad.cl for the console's GPU and, per kernel:
  - registers, LDS bytes, scratch, forbidden instructions and the whole-CU rule (pc/tern_isa.py's rules), and the
    VALU instructions of one pass of the chunk loop per weight and token (static);
  - in the emulator (pc/gcn_emu.py): exact integer sums against numpy, the instructions really executed per weight
    and token (two widths, so the kernel's start and end cancel), and the bits of every token's result (each split
    part) against today's kernel on the same data, for the 27B's widths with the engine's splits (--wide).
The activations' relayout (TERN_XU, tern_xu) is checked against numpy too.

Run: python tern_msad.py [--wide] [--no-emu]     (--wide: slow, about an hour)     (GARLIC_TOOLCHAIN = the folder with zig/, if not ./toolchain)
"""

import collections
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import gcn_emu as emu
import tern
import tern_isa

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "tern"
ZIG = Path(os.environ.get("GARLIC_TOOLCHAIN") or ROOT / "toolchain") / "zig" / "zig.exe"
CLANG = [str(ZIG)] + tern_isa.CLANG[1:]
E = 81
TODAY = {4: "tmv_t13_n4_w8_r1_c1_s4", 6: "tmv_t13_n6_w16_r1_c2_s4"}
TN_ARGS = "ppppppuuuuuup"
MSAD_ARGS = "ppppppuuuuuupu"

# The 27B's matrices: name, rows, cols, how many a token's pass has (64 layers, 16 with full attention)
SHAPES = [("mlp gate+up", 34816, 5120, 64), ("mlp down", 5120, 17408, 64), ("deltanet in", 16512, 5120, 48),
          ("deltanet out", 5120, 6144, 48), ("attention qkv", 14336, 5120, 16), ("attention o", 5120, 6144, 16)]


def engine_split(rows):
    """chat/engine_t27.inc t27_split: the split-K the engine uses for a matrix of `rows` rows (8-wave groups)."""
    groups = -(-((rows + 63) // 64) // 8)
    return 1 if groups >= 36 else min(8, -(-36 // groups))


def compile_asm(extra=()):
    OUT.mkdir(parents=True, exist_ok=True)
    src, s = ROOT / "shaders" / "tern_msad.cl", OUT / "tern_msad.s"
    subprocess.run(CLANG + [f"-I{ROOT / 'shaders'}"] + list(extra) + ["-S", str(src), "-o", str(s)], check=True)
    return s.read_text()


def info_of(name):
    p = name.split("_")
    if p[2][0] == "m":
        return dict(kind="msad", nt=int(p[2][1:]), waves=int(p[3][1:]))
    return dict(kind="tn", nt=int(p[2][1:]), waves=int(p[3][1:]), rpl=int(p[4][1:]))


def static_row(name, lines, meta):
    i = info_of(name)
    ops = [ln.split(";")[0].strip() for ln in lines]
    bad = tern_isa.forbidden([o for o in ops if o and not o.startswith(".") and not o.endswith(":")])
    vg, sg, lds = meta["next_free_vgpr"], meta["next_free_sgpr"], meta["group_segment_fixed_size"]
    if math.ceil(i["waves"] / 4) * math.ceil(vg / 4) * 4 >= 256:
        bad.append("whole-CU")
    if lds > 65536:
        bad.append("LDS>64K")
    per_simd, wgs, _ = tern_isa.waves_per_simd(vg, sg, lds, i["waves"])
    loop = collections.Counter()
    for depth, body in tern_isa.depth_blocks(lines):
        if depth == 1:
            loop.update(o.split()[0] for o in body)
    valu = sum(v for k, v in loop.items() if k.startswith("v_"))
    return dict(i, vgpr=vg, sgpr=sg, lds=lds, scratch=meta["private_segment_fixed_size"], waves_per_cu=wgs * i["waves"],
                forbidden=sorted(set(bad)), msad_loop=loop["v_msad_u8"], lane_moves=loop["v_writelane_b32"] +
                loop["v_readlane_b32"], loop_valu_wt=(valu / (256 * i["nt"]) if i["kind"] == "msad" else None))


# ---- data and runs ------------------------------------------------------------------------------------------------

def case_data(rng, nt, M, K, scales):
    codes = rng.integers(0, E, (M, K // 4), dtype=np.int32)
    x8 = rng.integers(-127, 128, (nt, K)).astype(np.int8)
    nb = K // 128
    if scales:
        sc = (np.abs(rng.standard_normal((M, nb))) * 0.02 + 1e-3).astype(np.float16)
        scb, srow = tern.pack_scales_u4(sc, tern.scale_table_example())
        dx = (np.abs(rng.standard_normal((nt, nb))) * 0.05 + 1e-3).astype(np.float32)
    else:   # scales and dx 1: the result is the exact integer sum
        ntiles = (M + 63) // 64
        scb = np.full((ntiles, nb // 2, 64), 0xFF, np.uint8)
        srow = np.concatenate([np.ones(ntiles * 64, np.float32), tern.scale_table_example()])
        dx = np.ones((nt, nb), np.float32)
    return codes, x8, scb, srow, dx


def relayout(x8, dx, T):
    """What TERN_XU makes: xu [ntg][K / 4][T] (x8 words ^ 0x80808080), dxu [ntg][nb][T]."""
    nt, K = x8.shape
    ntg = nt // T
    xw = tern.pack_x8(x8).reshape(ntg, T, K // 4).transpose(0, 2, 1) ^ np.uint32(0x80808080)
    return np.ascontiguousarray(xw), np.ascontiguousarray(dx.reshape(ntg, T, K // 128).transpose(0, 2, 1))


def _mem(*arrs):
    mem = emu.Memory(96 << 20)
    out = []
    for a in arrs:
        p = mem.alloc(max(np.asarray(a).nbytes, 4))
        mem.write(p, a)
        out.append(p)
    return mem, out


def run_msad(asm, name, codes, x8, scb, srow, dx, split=1, k=None):
    """y [split][nt][M] as uint32 (the parts themselves), and the instruction counts."""
    i = info_of(name)
    T, nt, M, K = i["nt"], x8.shape[0], codes.shape[0], x8.shape[1]
    assert nt % T == 0
    ntg, ntiles = nt // T, (M + 63) // 64
    xu, dxu = relayout(x8, dx, T)
    mem, (a_codes, a_sc, a_pat, a_xu, a_dxu, a_srow, a_y) = _mem(
        tern.pack_tl4(codes, E, 13, skew=True), scb, tern.patterns_t7().astype(np.int32), xu, dxu, srow,
        np.zeros(split * nt * M, np.float32))
    groups = 32 * -(-ntiles // 32) * ntg * split // i["waves"]
    counts = emu.run(k or emu.parse_kernel(asm, name), mem, groups, 64 * i["waves"],
                     emu.pack_args(MSAD_ARGS, a_codes, a_sc, a_pat, a_xu, a_dxu, a_y, K, M, ntiles, split, M, 0, a_srow,
                                   ntg))
    return mem.read(a_y, split * nt * M).view(np.uint32).reshape(split, nt, M).copy(), counts


def run_tn(asm, name, codes, x8, scb, srow, dx, split=1, k=None):
    """Today's kernel over the tokens NT at a time: y [split][nt][M] as uint32, and the counts of all the batches."""
    i = info_of(name)
    NT, nt, M, K = i["nt"], x8.shape[0], codes.shape[0], x8.shape[1]
    assert nt % NT == 0
    ntiles, per = (M + 63) // 64, 64 * i["waves"] * i["rpl"]
    k = k or emu.parse_kernel(asm, name)
    y, counts = np.zeros((split, nt, M), np.uint32), collections.Counter()
    for t0 in range(0, nt, NT):
        mem, (a_codes, a_sc, a_pat, a_x8, a_dx, a_srow, a_y) = _mem(
            tern.pack_tl4(codes, E, 13, skew=True), scb, tern.patterns_t7().astype(np.int32),
            tern.pack_x8(x8[t0:t0 + NT]), np.ascontiguousarray(dx[t0:t0 + NT]), srow,
            np.zeros(split * NT * M, np.float32))
        counts.update(emu.run(k, mem, (ntiles * 64 + per - 1) // per * split, 64 * i["waves"],
                              emu.pack_args(TN_ARGS, a_codes, a_sc, a_pat, a_x8, a_dx, a_y, K, M, ntiles, split, M, 0,
                                            a_srow)))
        y[:, t0:t0 + NT] = mem.read(a_y, split * NT * M).view(np.uint32).reshape(split, NT, M)
    return y, counts


def run_xu(asm, x8, dx, T):
    nt, K = x8.shape
    mem, (a_x8, a_dx, a_xu, a_dxu) = _mem(tern.pack_x8(x8), dx, np.zeros(nt * K // 4, np.uint32),
                                         np.zeros(nt * K // 128, np.float32))
    n = nt * (K // 4 + K // 128)
    emu.run(emu.parse_kernel(asm, "tern_xu"), mem, -(-n // 256), 256,
            emu.pack_args("ppppuuu", a_x8, a_dx, a_xu, a_dxu, K, nt, T))
    return mem.read(a_xu, nt * K // 4, np.uint32), mem.read(a_dxu, nt * K // 128)


def by_class(counts):
    c = {"valu": 0, "lds": 0, "salu": 0, "smem": 0, "vmem": 0, "ctrl": 0}
    for op, n in counts.items():
        k = tern_isa.classify(op)
        c[k if k in c else "ctrl"] += n
    return c


def per_weight_token(asm, name, rng):
    """Lane-operations per weight and token (every lane of every wave busy), from two widths."""
    i = info_of(name)
    run = run_msad if i["kind"] == "msad" else run_tn
    M = 32 * 64 if i["kind"] == "msad" else 64 * i["waves"] * i["rpl"]
    res = []
    for K in (512, 1024):
        _, counts = run(asm, name, *case_data(rng, i["nt"], M, K, False))
        res.append(by_class(counts))
    return {k: (res[1][k] - res[0][k]) * 64.0 / (512 * M * i["nt"]) for k in res[0]}


def exact_case(asm, name, rng, M, K, split, ntg=1):
    """The split parts' sums (scales and dx 1) against numpy's exact integers."""
    codes, x8, scb, srow, dx = case_data(rng, info_of(name)["nt"] * ntg, M, K, False)
    y, _ = run_msad(asm, name, codes, x8, scb, srow, dx, split)
    want = tern.ref_int(tern.weights_from_codes(codes, tern.patterns_t7()), x8).sum(axis=2)
    return np.array_equal(y.view(np.float32).sum(axis=0).astype(np.int64), want)


def bits_case(asm, name, rng, M, K, split, today=None):
    """Values (of every split part) whose bits differ from today's kernel's on the same data, and how many there are."""
    T = info_of(name)["nt"]
    today = today or TODAY[4 if T % 6 else 6]
    codes, x8, scb, srow, dx = case_data(rng, T, M, K, True)
    y, _ = run_msad(asm, name, codes, x8, scb, srow, dx, split)
    ref, _ = run_tn(asm, today, codes, x8, scb, srow, dx, split)
    return int((ref != y).sum()), y.size


def main():
    asm = compile_asm()
    ks = {n: v for n, v in tern_isa.kernels(asm).items() if n.startswith("tmv_")}
    rng = np.random.default_rng(2713)
    rows = {}
    print(f"{'kernel':26s} {'tok':>3s} {'vgpr':>4s} {'sgpr':>4s} {'lds':>6s} {'scr':>3s} {'waves/CU':>8s} "
          f"{'loop VALU/wt':>12s} {'lane moves':>10s}  forbidden")
    for name, (lines, meta) in ks.items():
        r = rows[name] = static_row(name, lines, meta)
        lv = f"{r['loop_valu_wt']:.3f}" if r["loop_valu_wt"] else "-"
        print(f"{name:26s} {r['nt']:3d} {r['vgpr']:4d} {r['sgpr']:4d} {r['lds']:6d} {r['scratch']:3d} "
              f"{r['waves_per_cu']:8d} {lv:>12s} {r['lane_moves']:10d}  {' '.join(r['forbidden']) or '-'}")
    if "--no-emu" in sys.argv:
        return
    fails = 0
    xu_ok = True
    for T in (8, 12, 16):
        x8 = rng.integers(-127, 128, (2 * T, 512)).astype(np.int8)
        dx = rng.standard_normal((2 * T, 4)).astype(np.float32)
        xu, dxu = run_xu(asm, x8, dx, T)
        wx, wd = relayout(x8, dx, T)
        xu_ok &= np.array_equal(xu, wx.reshape(-1)) and np.array_equal(dxu.view(np.uint32), wd.reshape(-1).view(np.uint32))
    fails += not xu_ok
    print(f"\ntern_xu against numpy (T 8, 12, 16; 2 groups of tokens): {'ok' if xu_ok else 'FAIL'}")
    print("\nIn the emulator: exact sums; lane-operations per weight and token")
    print(f"{'kernel':26s} {'exact':>6s} {'VALU':>6s} {'LDS':>6s} {'SALU':>6s} {'SMEM':>6s}")
    for name, r in rows.items():
        if r["forbidden"] or r["scratch"]:
            continue
        t = time.time()
        if r["kind"] == "msad":
            # one tile (2 of 64 rows a wave live), 33 tiles (two groups of tiles), 2 groups of tokens, split 2 and 3
            ok = (exact_case(asm, name, rng, 101, 512, 1) and exact_case(asm, name, rng, 33 * 64 + 5, 512, 1)
                  and exact_case(asm, name, rng, 101, 512, 1, ntg=2) and exact_case(asm, name, rng, 165, 1024, 2)
                  and exact_case(asm, name, rng, 165, 1536, 3))
            fails += not ok
            r["exact"] = bool(ok)
        if r["kind"] == "msad" and r["waves"] != 4:   # (the same wave code as the 4-wave variant: not counted again)
            print(f"{name:26s} {'ok' if r['exact'] else 'FAIL':>6s}   ({time.time() - t:.0f} s)", flush=True)
            continue
        r["per_wt"] = per_weight_token(asm, name, rng)
        pw = r["per_wt"]
        print(f"{name:26s} {('ok' if r.get('exact') else 'FAIL') if 'exact' in r else '-':>6s} {pw['valu']:6.3f} "
              f"{pw['lds']:6.3f} {pw['salu']:6.3f} {pw['smem']:6.3f}   ({time.time() - t:.0f} s)", flush=True)
    print("\nBits against today's kernel on the same data, every split part (values that differ / values):")
    small = [(165, 1024, 1), (165, 1536, 3)]
    wide = [(130, K, engine_split(R)) for _, R, K, _ in SHAPES[:4]]   # the 27B's widths with the engine's splits
    for name, r in rows.items():
        if r["kind"] != "msad" or not r.get("exact"):
            continue
        for M, K, split in small + (wide if "--wide" in sys.argv and r["waves"] == 4 else []):
            t = time.time()
            d, n = bits_case(asm, name, rng, M, K, split)
            fails += d != 0
            print(f"  {name:26s} K={K:5d} split {split}: {d}/{n}   ({time.time() - t:.0f} s)", flush=True)
    print(f"\n{fails} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
