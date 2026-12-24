// The model's state written out by the caller and back (engine.h park_out_*, engine_park_runs; the API keeps it in
// files: api_run.inc): the 27B's parked state, or the 9B's state (no windowed layers: no rings). engine.c includes
// this after asr27_gate; tests/engine_park_test.c too, with its own engine.
//
// The runs: each Gated DeltaNet layer's conv state and state, the MTP head's carry, each windowed layer's ring (what
// engine_park_save copies, in the same order). The GPU is idle between calls (every submission is waited for, and
// leaves its writes where the CPU sees them); what the CPU writes is fenced before the next submission, as
// engine_reset does.

// Positions from pos0 on are about to be written (engine_kv_touch): a state written out after more positions than
// pos0 no longer stands for them
static void park_out_touch(Engine* e, int pos0) {
    for (int s = 0; s < ENGINE_PARK_SLOTS; s++)
        if (e->park_out_n[s] && pos0 < e->park_out_n[s]) e->park_out_n[s] = 0;
}

int engine_park_runs(Engine* e, int slot, int n, int how, ConvRunFn run, void* io) {
    if (e->stage_weights || !e->qwen35 || slot < 0 || slot >= ENGINE_PARK_SLOTS || n <= 0 || n > (int)e->max_seq) return -1;
    if (e->a27_state && asr27_gate(e)) return -1;   // (memory lent to the dictation: as engine_run)
    if (e->a27_head) return -1;   // (the MTP head's memory, the carry's, is not back from the dictation yet)
#ifdef GARLIC_SPEC
    int carry = spec_carry() != 0;
#else
    int carry = 0;
#endif
    if (how == ENGINE_PARK_OUT) e->park_out_n[slot] = 0;
    if (how == ENGINE_PARK_IN && (e->park_out_n[slot] != n || e->park_out_carry[slot] != carry)) return -1;
    int bad = 0;
    for (uint32_t i = 0; i < e->n_layers && !bad; i++) {
        if (full_attention(e, i)) continue;
        bad = run(io, (void*)(uintptr_t)e->kc[i], e->conv_n * 12) ||
              run(io, (void*)(uintptr_t)e->vc[i], e->state_bytes);
    }
#ifdef GARLIC_SPEC
    if (carry && !bad) bad = run(io, (void*)(uintptr_t)spec_carry(), (uint64_t)e->hidden * 4);
#endif
    uint64_t rb = t27_ring_bytes(e, NULL);
    for (uint32_t i = 0; e->win && i < e->n_layers && !bad; i++)
        if (e->win_layers >> i & 1) bad = run(io, (void*)(uintptr_t)e->kc[i], rb);
    if (how == ENGINE_PARK_IN) __asm__ volatile("sfence" ::: "memory");
    if (how == ENGINE_PARK_OUT && !bad) e->park_out_n[slot] = n, e->park_out_carry[slot] = carry;
    return bad ? -1 : 0;
}
