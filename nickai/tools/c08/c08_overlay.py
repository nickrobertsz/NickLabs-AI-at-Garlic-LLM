#!/usr/bin/env python3
"""C08 engine overlay: N-block TurboQuant KV cache (context > 16K).

Applies exact, checked edits (same convention as native-app/tools/prepare_engine.py) to the generated
native engine (native-app/build/engine) and writes the result to campaigns/08/build/engine.

Behaviour is unchanged unless BOTH the kernels.bin has a tq_nblk_<N> marker kernel (attn_tq.h built with
TQ_NBLK=N > 2, see campaigns/08/build/shaders_nb) AND the backend sets eng_ctx_blocks > 2. Then:
  max_seq = min(eng_ctx_blocks, N) * 8192; one contiguous KV region of blocks x (n_full x 2 x kb) bytes,
  block stride tq_split = n_full x 2 x kb (attn_tq.h TQ_AT: block p / 8192 at that stride); no lendable kv_hi
  (NickLabs has no voice mode); attn_part laid out for the compiled N; the MTP head's cache follows max_seq.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'native-app/build/engine'   # with an argument: changed in place
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'campaigns/08/build/engine'


def once(s, old, new, what):
    assert s.count(old) == 1, f'overlay anchor changed ({what}): {old[:90]!r}'
    return s.replace(old, new, 1)


def kvflex(s, h):
    """KVFLEX experiment (2026-12-01): the LAST TurboQuant KV block in flexible memory.

    Off unless the backend sets eng_kv_flex (MiB of flexible memory to map) > 0 AND the C08 N-block path is active.
    reserve_garlic then reserves one virtual range = arena + flexible tail, maps the direct-memory arena at its start
    and the flexible memory right after it (both MAP_FIXED, CPU+GPU read/write). The N-block KV region is placed at
    the TOP of the arena so that its last block continues, contiguously, into the flexible tail (the shader addresses
    block p at base + p * stride). Any failure -> today's exact mapping/allocation, with the reason in
    eng_kv_flex_status (logged by the backend). Nothing else moves.
    """
    s = once(s, 'int eng_margin_mb = 64;',
             'int eng_margin_mb = 64;\n'
             'int eng_kv_flex = 0;                 // KVFLEX: MiB of flexible memory after the arena for the last KV block (0 = off)\n'
             'char eng_kv_flex_status[192] = "off";\n'
             'static uint64_t g_flex_tail = 0;     // KVFLEX: bytes of flexible memory mapped right after the arena', 'kvflex globals')
    s = once(s, 'static int reserve_garlic(Engine* e) {',
             'int32_t sceKernelReserveVirtualRange(void**, size_t, int32_t, size_t);   // KVFLEX (as in OpenOrbis libkernel.h)\n'
             'static int kvflex_map(Engine* e, uint64_t size, off_t off) {   // KVFLEX: 1 = arena + flexible tail mapped\n'
             '    uint64_t tail = (((uint64_t)eng_kv_flex << 20) + 0x1FFFFFull) & ~0x1FFFFFull;\n'
             '    void* base = NULL;\n'
             '    int r = sceKernelReserveVirtualRange(&base, size + tail, 0, ALIGN_2MB);\n'
             '    if (r) { snprintf(eng_kv_flex_status, sizeof eng_kv_flex_status, "fallback: reserve range rc=0x%08x", (unsigned)r); return 0; }\n'
             '    void* a = base;\n'
             '    r = sceKernelMapDirectMemory(&a, size, 0x33, 0x10 /* fixed */, off, ALIGN_2MB);\n'
             '    if (r || a != base) { sceKernelMunmap(base, size + tail); snprintf(eng_kv_flex_status, sizeof eng_kv_flex_status, "fallback: map arena fixed rc=0x%08x", (unsigned)r); return 0; }\n'
             '    void* t = (char*)base + size;\n'
             '    r = sceKernelMapFlexibleMemory(&t, tail, 0x33, 0x10 /* fixed */);\n'
             '    if (r || t != (void*)((char*)base + size)) { sceKernelMunmap(base, size + tail); snprintf(eng_kv_flex_status, sizeof eng_kv_flex_status, "fallback: map flexible tail %u MiB rc=0x%08x", (unsigned)(tail >> 20), (unsigned)r); return 0; }\n'
             '    e->mem = base;\n'
             '    e->mem_size = size;\n'
             '    g_flex_tail = tail;\n'
             '    snprintf(eng_kv_flex_status, sizeof eng_kv_flex_status, "mapped: arena %u MiB + flexible tail %u MiB", (unsigned)(size >> 20), (unsigned)(tail >> 20));\n'
             '    return 1;\n'
             '}\n\n'
             'static int reserve_garlic(Engine* e) {', 'kvflex_map')
    s = once(s, '        if (sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), size, ALIGN_2MB, 3, &off)) return -1;\n'
                '        if (sceKernelMapDirectMemory(&addr, size, 0x33, 0, off, ALIGN_2MB)) {',
             '        if (sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), size, ALIGN_2MB, 3, &off)) return -1;\n'
             '        if (eng_ctx_blocks > 2 && eng_kv_flex > 0 && kvflex_map(e, size, off)) return 0;   // KVFLEX experiment (else: the usual mapping)\n'
             '        if (sceKernelMapDirectMemory(&addr, size, 0x33, 0, off, ALIGN_2MB)) {', 'reserve_garlic mapping')
    # 1.23 already allocates nblk contiguous blocks at stride S. A retry can
    # change nblk, so restore the original arena limit before laying it out again.
    s = once(s, '    uint64_t layout_mark = e->next;',
             '    uint64_t layout_mark = e->next, arena_size = e->mem_size;', 'arena size')
    s = once(s, '        e->next = layout_mark;',
             '        e->next = layout_mark; e->mem_size = arena_size;', 'kvflex retry')
    # 32K does not fit beside the MTP head on a console without the second memory block; upstream then goes to 16K.
    s = once(s, '(e->max_seq = 2 * 8192, 1) : 0;',
             '(e->max_seq = e->max_seq > 3 * 8192 && (e->tq32 || g_tq_nblk > 2) ? 3 * 8192 : 2 * 8192, 1) : 0;', '24K step')
    alloc = '        uint64_t all = gpu_alloc(e, S + e->kv_split > nblk * S ? S + e->kv_split : nblk * S);'
    s = once(s, alloc, """        uint64_t all = 0;
        if (g_nb > 2 && g_flex_tail) {
            uint64_t below = (nblk - 1) * S;
            if (g_flex_tail >= S && ((e->next + 255) & ~255ull) + below <= e->mem_size) {
                e->mem_size -= below;
                all = (uint64_t)(uintptr_t)(e->mem + e->mem_size);
                snprintf(eng_kv_flex_status, sizeof eng_kv_flex_status, "on: block %d of %d (%u MiB) in flexible memory; arena now %u MiB",
                         g_nb, g_nb, (unsigned)(S >> 20), (unsigned)(e->mem_size >> 20));
            } else {
                snprintf(eng_kv_flex_status, sizeof eng_kv_flex_status, "fallback: tail %u MiB < block %u MiB or no room for %d blocks",
                         (unsigned)(g_flex_tail >> 20), (unsigned)(S >> 20), g_nb - 1);
            }
        }
        if (!all) all = gpu_alloc(e, S + e->kv_split > nblk * S ? S + e->kv_split : nblk * S);""", 'kv allocation kvflex')
    h = once(h, 'extern int eng_ctx_blocks;          // C08',
             'extern int eng_ctx_blocks;          // C08\nextern int eng_kv_flex;              // KVFLEX experiment\nextern char eng_kv_flex_status[192];', 'engine.h kvflex externs')
    return s, h


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if OUT.resolve() != SRC.resolve():
        for p in SRC.iterdir():
            if p.is_file():
                (OUT / p.name).write_bytes(p.read_bytes())
    s = (SRC / 'engine.c').read_text()
    assert 'C08' not in s, 'engine.c already has the C08 overlay (re-run prepare_engine.py first)'

    s = once(s, 'int eng_margin_mb = 64;',
             'int eng_margin_mb = 64;\n'
             'int eng_ctx_blocks = 2;      // C08: TurboQuant KV blocks of 8192 positions wanted (> 2 needs tq_nblk_<N>)\n'
             'static int g_tq_nblk = 2;    // C08: blocks the kernels.bin supports (marker kernel tq_nblk_<N>)\n'
             'static int g_nb = 2;         // C08: blocks in use', 'globals')

    s = once(s, '    if (load_index(e, dir)) return -1;',
             '    g_tq_nblk = g_nb = 2; g_flex_tail = 0; strcpy(eng_kv_flex_status, "off");\n'
             '    if (load_index(e, dir)) return -1;', 'reset block layout')
    marker = '            if (!strcmp(e->k[i].name, "mm_q4i_rows")) e->tq16 = 1;'
    s = once(s, marker, marker + '\n'
             '            if (!strncmp(e->k[i].name, "tq_nblk_", 8)) g_tq_nblk = atoi(e->k[i].name + 8);',
             'marker detection')

    ctx = '    if (e->tq && e->tq16) e->max_seq = e->tq32 && (!eng_ctx_max || eng_ctx_max >= 4 * 8192) ? 4 * 8192 : 2 * 8192;'
    s = once(s, ctx, ctx + '\n'
             '    if (e->tq && e->tq16 && g_tq_nblk > 2 && eng_ctx_blocks > 2) {\n'
             '        g_nb = eng_ctx_blocks < g_tq_nblk ? eng_ctx_blocks : g_tq_nblk;\n'
             '        e->max_seq = (uint32_t)g_nb * 8192;\n'
             '    }', 'max_seq')
    s = once(s, '        if (!S) S = 256;',
             '        if (!S) S = 256;\n'
             '        if (g_nb > 2) g_nb = (int)nblk;   // possible layout retry', 'blocks in use')
    s = once(s, '        e->kv_split = e->t27 ? 0 :',
             '        e->kv_split = (e->t27 || g_nb > 2) ? 0 :', 'nothing to lend')

    s = once(s, '    if (e->tq16 && part_seq < 16384) part_seq = 16384;',
             '    if (e->tq16 && part_seq < 16384) part_seq = 16384;\n'
             '    if (e->tq16 && g_tq_nblk > 2 && part_seq < (uint32_t)g_tq_nblk * 8192) part_seq = (uint32_t)g_tq_nblk * 8192;   // C08: TQ_MAX_BLOCKS',
             'attn_part')

    s = once(s, '        snprintf(path, sizeof(path), "%s/kernels.bin", dir);',
             '        if (eng_kernels_name[0] == \'/\') snprintf(path, sizeof(path), "%s", eng_kernels_name);   // C08: backend-pinned file in the app data dir\n'
             '        else snprintf(path, sizeof(path), "%s/%s", dir, eng_kernels_name);',
             'kernels file name')
    s = once(s, 'int eng_ctx_blocks = 2;',
             'const char* eng_kernels_name = "kernels.bin";   // C08: set by the backend only after it pinned the file\nint eng_ctx_blocks = 2;',
             'kernels name global')
    h = (SRC / 'engine.h').read_text()
    h = once(h, 'extern int eng_margin_mb;',
             'extern int eng_margin_mb;\nextern int eng_ctx_blocks;          // C08\nextern const char* eng_kernels_name; // C08', 'engine.h externs')
    s, h = kvflex(s, h)
    (OUT / 'engine.c').write_text(s)
    (OUT / 'engine.h').write_text(h)
    # spec_layout in 1.23 already sizes the MTP cache from max_seq.
    print(f'C08 overlay: N-block TurboQuant and KVFLEX -> {OUT}')


if __name__ == '__main__':
    main()
