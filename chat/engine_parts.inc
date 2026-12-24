// How long a submission may run (included by engine.c before engine_run; tests/engine_parts_test.c checks it).
//
// A PS4 Pro on firmware 9.00 ends the app with an error when it closes (CE-34878-0) once it has run a submission of
// about one second of the base console's GPU work, and not after submissions of half that or less (four rounds of test
// builds on two such Pros, December 2026; consoles on other firmware close cleanly either way). So the prompt's
// batches go in parts of whole layers, none of more than PART_S seconds of the base console's work, sized by the GPU
// time per token and layer of the part before, and the CPU reads the next batch's rows from the disk while the parts
// run. Neo mode does the same work up to 2.3 times as fast (36 compute units at 911 MHz against 18 at 800), a Pro with
// Pro mode off up to 1.14 times: their seconds count that much more. A part gives the same bits as the whole batch for
// the same GPU time; each cut adds the wait between two submissions.
#define PART_S 0.5

static double part_target(const Engine* e) { return PART_S / (e->neo ? 2.3 : e->neo_hw ? 1.14 : 1.0); }

// layers of a batch of k tokens in the next part, of the `left` still to run
static uint32_t part_layers(const Engine* e, uint32_t k, uint32_t left) {
    if (e->part_tl <= 0.0) return left;   // (not timed yet: the first batch is of 8 tokens at most, see PF_FIRST)
    double fit = part_target(e) / ((double)k * e->part_tl);
    if (fit >= left) return left;
    uint32_t L = fit < 1.0 ? 1 : (uint32_t)fit;
    return L >= 4 ? L - L % 4 : L;   // (whole groups of three DeltaNet layers and a full-attention one)
}

// of the next batch's k1 rows, how many are read once the part ending at layer l1 (of n_layers) is on its way: a share
// as large as the part's, all of them with the last part
static int part_rows(int k1, uint32_t l1, uint32_t n_layers) {
    return l1 >= n_layers ? k1 : (int)((uint64_t)k1 * l1 / n_layers);
}

// tokens a submission when the prompt goes token by token: one to time it, then as many as fit in part_target
static int steps_per(const Engine* e) {
    if (e->step_s <= 0.0) return 1;
    double fit = part_target(e) / e->step_s;
    return fit >= STEPS_PER_SUBMIT ? STEPS_PER_SUBMIT : fit < 1.0 ? 1 : (int)fit;
}
