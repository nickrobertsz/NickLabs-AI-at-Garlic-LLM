// Host test for chat/api_run.inc (the API's model side), with a mock engine and tokenizer, so the job logic runs
// without the PS4. The real file is included as main.c includes it. Every test runs twice: one token per step
// (engine_run), and several per step as with the MTP head (engine_spec_step).
// chat/api_proto.c is included too, so that its allocations can be made to fail (test_alloc_failures).
// Build and run: gcc -std=gnu99 -Wall -Wextra -g -fsanitize=address,undefined -I chat tests/api_run_test.c -o build/api_run_test && build/api_run_test
// (on Windows: zig cc instead of gcc, -fsanitize=undefined only)
// The 27B's side: the same with -DGARLIC_27B (-o build/api_run27_test). Its kept state is the engine's parked state
// (engine_park_save), and a mock model with a state of its own answers (test27_*): every request is run twice from the
// same point, from the kept state and reading the whole prompt, and the two answers must be the same.
// The 9B's second kept state (the engine's pin, with a second block of GPU memory) has a mock model too (test_pin).
// The 9B's conversation on the disk (chat/conv_disk.c, included here with its real files, in the folder given as the
// first argument, or build): test_conv. The copies in files (the same file code, files in that folder): the 27B's
// question's copy while a run's tip has the park (test27_tools), copies past the park's floor or with no park
// (test27_disk, and the tool-call run crossing the floor: test_tool_chain 5 and 6); the 9B's tips, as its dictation
// memory has room for one copy only, as on the console (test_tool_chain; 5: room for two). Both: what a file costs
// (test_cost_spike), the files removed at the start (test_park_clean).
// An agent's run of 15 tool calls, in both builds (test_tool_chain): every step read from the kept state and whole,
// the same answers, and the tokens each step reads printed ("tool chain of 15 steps ..."). Where one copy is all that
// is kept, every request reads no more than one copy kept as in 1.22 would (oracle_step), and a short run after long
// instructions, then a new question or a changed step, prints both (test_reviewer_case: "instructions of ...").
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "close_fail.h"   // (a close that fails: test_room_unknown)
#include "api.h"
#include "api_proto.h"

// ---- mock model and tokenizer ----------------------------------------------------------------------------------------
#define IM_START 1000u
#define IM_END 1001u
#define THINK 1002u
#define THINK_END 1003u
#define EOS2 1004u

typedef struct {
    int qwen35, ctx_limit;
    uint32_t eos, eos2;
    char error[160];
    struct {
        uint64_t ws_begin, ws_end;   // the dictation's work memory (0, 0: none, so the API keeps no state)
    } asr;
#ifdef GARLIC_27B
    int packs, pack_cur;          // (no lm_head slot: engine_lm_pack is never called)
    int park_n;                   // the parked state (engine.h park_*)
    uint32_t park_floor;
    uint32_t park_reach;          // the test's: the park's floor, 0 = no place for it
#else
    uint64_t pin_cap;             // the second kept state's place (engine.h pin_*; 0: none, as without a second block)
    int pin_n;
#endif
    int park_out_n[2];            // the states written out (engine_park_runs)
} MockEngine;
static MockEngine eng = {.qwen35 = 1, .ctx_limit = 4096, .eos = 1005, .eos2 = EOS2};
static int api_snap_n;   // (main.c's)
static int saves, restores, restored_at;   // the state copies of the mock engine, and where reading went on after one
#ifndef GARLIC_27B
// ---- the 9B: a mock model with a state worth keeping ---------------------------------------------------------------
// The model's state is a hash of every id fed, in order (m_state); its attention cache the ids by position (m_kv).
// With model_on it draws every token from both (m_draw): a state put back at the wrong place, or a cache that
// something else wrote meanwhile, gives another reply than reading the whole prompt. The kept states are copies of
// m_state: the dictation memory's two (m_snap at its start, the question's; m_tip after it, a tip's) and the engine's
// pin (m_pin), which a write before it drops.
static int model_on, pin_saves, pin_loads;
static uint32_t m_state, m_kv[65536], m_snap, m_tip, m_pin;
static uint32_t m_mix(uint32_t h, uint32_t v) {
    h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h * 0x85ebca6bu;
}
static void m_feed(uint32_t id, int p) {
    m_state = m_mix(m_state, id);
    m_kv[p] = id;
}
static uint32_t m_draw(int p, float temperature, unsigned sd) {   // the token after position p
    (void)temperature, (void)sd;   // (the 9B's seed moves on with every piece read: the tests draw at temperature 0)
    uint32_t h = m_state;
    for (int q = 0; q <= p; q++) h = m_mix(h, m_kv[q]);
    h = m_mix(h, 7);
    return h % 40 == 0 ? IM_END : 'a' + 1 + h % 26;
}
static void m_touch(MockEngine* e, int pos0, int n) {   // (engine_kv_touch)
    (void)n;
    if (e->pin_n && pos0 < e->pin_n) e->pin_n = 0;
    for (int s = 0; s < 2; s++)
        if (e->park_out_n[s] && pos0 < e->park_out_n[s]) e->park_out_n[s] = 0;
}
static uint64_t engine_state_size(const MockEngine* e) {
    (void)e;
    return 4096;
}
// (with a real work memory, test_conv's m_ws, the state's 4096 bytes are there: the state itself and words that
// follow from it, so a state read back from the disk is the one that was kept or is seen not to be. Without one, the
// places are only addresses.) A copy that does not lie wholly in the work memory would write past its end, or read
// what is not a copy, on the console: counted (ws_outside, always 0) and refused.
static int tip_saves, tip_loads, ws_outside;
static int engine_state_copy(MockEngine* e, uint64_t buf, int save) {
    if (buf < e->asr.ws_begin || buf + engine_state_size(e) > e->asr.ws_end) return ws_outside++, -1;
    int tip = buf != e->asr.ws_begin;
    uint32_t* w = e->asr.ws_begin ? (uint32_t*)(uintptr_t)buf : NULL;
    uint32_t* m = tip ? &m_tip : &m_snap;
    if (save) {
        saves++, *m = m_state, tip_saves += tip;
        for (int i = 0; w && i < 1024; i++) w[i] = i ? m_mix(m_state, (uint32_t)i) : m_state;
    } else {
        if (w) *m = w[0];
        for (int i = 1; w && i < 1024; i++)
            if (w[i] != m_mix(*m, (uint32_t)i)) *m ^= 0x5a5a5a5au;
        restores++, restored_at = -2, m_state = *m, tip_loads += tip;   // (the next prompt call says where it goes on)
    }
    return 0;
}
// ---- the conversation on the disk: the real files, the mock model's cache and state --------------------------------
#include "../chat/conv_disk.c"
static char conv_prefix[400] = "build/api_run_test_conv";
#define API_CONV_PREFIX conv_prefix
static int conv_on, conv_loads;        // the mock's cache is one that is kept; caches read back from the disk
static uint32_t m_model = 1;           // (another model: another name in the files)
static uint64_t m_weights = 5;         // (the hash of the weights file's pieces; 0: the file cannot be read)
static const char* m_app = "1.21";
static uint32_t m_ws[2048];            // the dictation's work memory, when the test gives it one (room for two)
static const char* app_version(void) { return m_app; }
static uint32_t engine_conv_pos_bytes(const MockEngine* e) {
    (void)e;
    return conv_on ? 4 : 0;
}
static int engine_conv_runs(void* e, uint32_t pos0, uint32_t n, ConvRunFn run, void* io) {
    (void)e;
    return pos0 + n > 65536 ? -1 : run(io, &m_kv[pos0], 4ull * n);
}
static void engine_conv_sig(const MockEngine* e, const char* app, ConvSig* sig) {
    memset(sig, 0, sizeof(*sig));
    sig->format = CONV_FORMAT, sig->per_pos = 4, sig->state_bytes = (uint32_t)engine_state_size(e);
    sig->idx_hash = m_model, sig->weights_hash = m_weights;
    if (!m_weights) sig->per_pos = 0;
    snprintf(sig->app, sizeof(sig->app), "%s", app);
}
static void engine_conv_loaded(MockEngine* e, int n) {
    m_touch(e, 0, n);
    conv_loads++;
}
static int engine_pin_save(MockEngine* e, int n) {
    e->pin_n = 0;
    if (!e->pin_cap || n <= 0) return -1;
    m_pin = m_state;
    e->pin_n = n;
    pin_saves++;
    return 0;
}
static int engine_pin_load(MockEngine* e) {
    if (!e->pin_n) return -1;
    m_state = m_pin;
    pin_loads++, restored_at = -2;
    return 0;
}
static void engine_pin_drop(MockEngine* e) { e->pin_n = 0; }
#endif
#ifdef GARLIC_27B
#include "code_mode.h"
static int engine_lm_pack(MockEngine* e, int code) {
    (void)e, (void)code;
    return 0;
}

// ---- the 27B: the engine's parked state, and a mock model with a state worth keeping ------------------------------
// The model's "Gated DeltaNet state" is a hash of every id fed, in order (m_state); its attention cache the ids by
// position (m_kv); its windowed layers a ring of M_RING slots that a position sees M_WIN back (m_ring: position, id).
// With model_on it draws every token from all three (m_draw): a state put back at the wrong place, a cache that
// something else wrote meanwhile, a ring not put back or a seed that differs give another reply than reading the whole
// prompt. The park is where the engine's is: writes past park_reach reach it (they spoil m_park, and drop it).
#define M_WIN 48
#define M_RING 64
static int model_on, park_rings_off;   // (park_rings_off: a park without the rings, to see that the test notices)
static uint32_t m_state, m_kv[32768], m_ring[M_RING][2];
static struct {
    uint32_t state, ring[M_RING][2];
} m_park;
static uint32_t m_mix(uint32_t h, uint32_t v) {
    h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h * 0x85ebca6bu;
}
static void m_feed(uint32_t id, int p) {
    m_state = m_mix(m_state, id);
    m_kv[p] = id;
    m_ring[p % M_RING][0] = (uint32_t)p, m_ring[p % M_RING][1] = id;
}
static uint32_t m_draw(int p, float temperature, unsigned sd) {   // the token after position p
    uint32_t h = m_state;
    for (int q = 0; q <= p; q++) h = m_mix(h, m_kv[q]);
    for (int q = p - M_WIN + 1 > 0 ? p - M_WIN + 1 : 0; q <= p; q++)
        h = m_mix(h, m_ring[q % M_RING][0] == (uint32_t)q ? m_ring[q % M_RING][1] : 0xdeadu);
    if (temperature > 0.0f) h = m_mix(h, sd);
    h = m_mix(h, 7);
    return h % 40 == 0 ? IM_END : 'a' + 1 + h % 26;
}
static void m_touch(MockEngine* e, int pos0, int n) {   // (engine_kv_touch)
    if (e->park_n && (pos0 < e->park_n || pos0 + n > (int)e->park_floor)) e->park_n = 0;
    for (int s = 0; s < 2; s++)
        if (e->park_out_n[s] && pos0 < e->park_out_n[s]) e->park_out_n[s] = 0;
    if (e->park_reach && pos0 + n > (int)e->park_reach) m_park.state ^= 0x5bd1e995u;   // (the cache wrote there)
}
static int engine_park_room(const MockEngine* e, int n, uint32_t* reach) {
    if (reach) *reach = e->park_reach;
    return e->park_reach && n > 0 && n <= (int)e->park_reach;
}
static int engine_park_save(MockEngine* e, int n) {
    e->park_n = 0;
    if (!engine_park_room(e, n, NULL)) return -1;
    m_park.state = m_state;
    memcpy(m_park.ring, m_ring, sizeof(m_ring));
    e->park_n = n, e->park_floor = e->park_reach;
    saves++;
    return 0;
}
static int engine_park_load(MockEngine* e) {
    if (!e->park_n) return -1;
    m_state = m_park.state;
    if (!park_rings_off) memcpy(m_ring, m_park.ring, sizeof(m_ring));
    restores++, restored_at = -2;
    return 0;
}
#endif
// The state written out and back (the real files: chat/conv_disk.c's conv_blob_*), as the engine's runs: the
// "Gated DeltaNet state", the 27B's rings, and a few KiB more so that a file is more than one buffer of conv_disk.c
#ifdef GARLIC_27B
#include "../chat/conv_disk.c"
static char park_path[400] = "build/api_run27_park", park_other[400] = "build/api_run27_other";
#else
static char park_path[400] = "build/api_run9_park", park_other[400] = "build/api_run9_other";
#endif
enum { ENGINE_PARK_IN, ENGINE_PARK_OUT, ENGINE_PARK_COUNT };
#define API_PARK_PATH park_path
#define API_PARK_OTHER park_other   // (the other model's files, in the package with both)
#define PARK_FREE_PLENTY (1ll << 40)
static long long park_free = PARK_FREE_PLENTY;   // what the disk says it has free (-1: it does not say)
#define API_PARK_FREE(path) ((void)(path), park_free)
static int disk_saves[2], disk_loads[2];   // (the question's file, the tip's)
// the test's clock; what a write or read of the state, a token read, takes; and the next writes' extra time
static double now_t, park_secs, tok_secs, park_out_slow;
static uint8_t m_pad[300 << 10];
static int engine_park_runs(MockEngine* e, int slot, int n, int how, ConvRunFn run, void* io) {
    if (!e->qwen35 || n <= 0 || slot < 0 || slot > 1) return -1;
    if (how == ENGINE_PARK_OUT) e->park_out_n[slot] = 0;
    if (how == ENGINE_PARK_IN && e->park_out_n[slot] != n) return -1;
    int bad = run(io, &m_state, sizeof(m_state));
#ifdef GARLIC_27B
    static uint32_t no_rings[M_RING][2];
    bad = bad || run(io, how == ENGINE_PARK_IN && park_rings_off ? no_rings : m_ring, sizeof(m_ring));
#endif
    bad = bad || run(io, m_pad, sizeof(m_pad));
    if (how != ENGINE_PARK_COUNT) now_t += park_secs + (how == ENGINE_PARK_OUT ? park_out_slow : 0);
    if (how == ENGINE_PARK_OUT && !bad) e->park_out_n[slot] = n, saves++, disk_saves[slot]++;
    if (how == ENGINE_PARK_IN && !bad) restores++, disk_loads[slot]++, restored_at = -2;
    return bad ? -1 : 0;
}
static int disk_saves_all(void) { return disk_saves[0] + disk_saves[1]; }
#ifdef GARLIC_27B
static int tip_saves_all(void) { return 0; }
#else
static int tip_saves_all(void) { return tip_saves; }   // (the tips' copies in the work memory)
#endif
static int disk_loads_all(void) { return disk_loads[0] + disk_loads[1]; }
typedef struct {
    int dummy;
} Tokenizer;
static Tokenizer tok;
static int pos, need_close, hist_n, hist_done, thinking, think_turn, sys_pre, msgs_cleared;
static unsigned seed = 1;
static uint32_t next_token;
typedef struct {
    int scroll;
} ChatView;
static ChatView view;
static int fail_engine_at = -1;   // the engine fails on this call (-1: never)
#define GARLIC_SPEC 1             // (as the 9B app: api_run.inc asks spec_active before every step)
static int spec_on;               // the mock MTP head is on: a step keeps up to spec_keep tokens of its draft
static int spec_keep = 2;
static int next_pos, pos_errors;  // where the next token must go; steps given another position
static int ctx_errors;            // tokens given a position past the context window (eng.ctx_limit)
static int fed;                   // tokens of the reply fed to the model
// what main.c shows of a job: begun and ended (they must pair), and Circle held from stop_at tokens on (-1: never)
static int chat_begun, chat_ended, chat_replies, stop_at = -1;
// the console's reasoning setting (R3) and its cap, as main.c has them
static int think_on, think_cap = 1024;
#define THINK_T 0.7f
#define THINK_CLOSE "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"
static float first_temp, last_temp;   // the temperature of the prompt, and of the last step
static int close_fed;                 // ids fed in one go after the prompt (the closing sentence of a cut reasoning)
static uint32_t prompt_last;          // the prompt's last id
static uint32_t prompt_hash;          // all of the prompt's ids (test_alloc_failures: never a prompt cut short)

// Scripted reply: the model emits script[k], then IM_END. Tokens 500/501 are the two halves of "é".
static const uint32_t* script;
static int script_len, script_k, engine_calls, prompt_len_seen;
static char wire[1 << 23];
static size_t wire_n;
static int wire_fail;   // the client has gone: sends fail
static int sends_left = -1;   // sends that still succeed (-1: all)

int api_send(int fd, const char* p, size_t n) {
    (void)fd;
    if (wire_fail) return -1;
    if (sends_left == 0) return -1;
    if (sends_left > 0) sends_left--;
    if (wire_n + n >= sizeof(wire)) return -1;
    memcpy(wire + wire_n, p, n);
    wire_n += n;
    wire[wire_n] = 0;
    return 0;
}
const char* api_model(void) { return "Qwen3.5-9B"; }
static int client_left;   // the client of a waiting request has closed its connection
static int gone_after = -1;   // the client closes its connection once this many tokens of the reply are fed
static int gone_at_call = -1; // ... or once the engine has run this many times in a request (the prompt's pieces)
int api_client_gone(int fd) {
    (void)fd;
    return client_left || (gone_after >= 0 && fed >= gone_after) || (gone_at_call >= 0 && engine_calls >= gone_at_call);
}
static void say(const char* fmt, ...) {
    (void)fmt;
}
static double now(void) { return now_t; }
static int prompt_phase;   // between api_chat_begin and api_chat_reply: the engine reads the prompt
static void api_chat_begin(void) {   // (the real one clears the conversation)
    chat_begun++, msgs_cleared++;
    prompt_phase = 1, prompt_len_seen = 0, prompt_hash = 0;
}
static void api_chat_reply(void) {   // (the reply begins with the token the prompt's last piece drew)
    chat_replies++, prompt_phase = 0;
    if (script_k < script_len) script_k++;
}
static int api_chat_step(int produced) { return stop_at >= 0 && produced >= stop_at; }
static void api_chat_end(void) { chat_ended++, prompt_phase = 0; }
static int tok_encode(const Tokenizer* t, const char* s, uint32_t* out, int max);
// as main.c
static int encode_into(uint32_t* ids, int n, int max, const char* text) { return n + tok_encode(&tok, text, ids + n, max - n); }
static void engine_reset(MockEngine* e) {
    (void)e;
    m_state = 0;
}

// one byte per token (id = byte + 1), so prompts are easy to count
static int tok_encode(const Tokenizer* t, const char* s, uint32_t* out, int max) {
    (void)t;
    int n = 0;
    for (const char* p = s; *p && n < max; p++) out[n++] = (uint8_t)*p + 1;
    return n;
}
static int tok_piece(const Tokenizer* t, uint32_t id, const uint8_t** bytes) {
    (void)t;
    static const uint8_t e_lead[] = {0xC3}, e_tail[] = {0xA9}, dot_blank[] = {'.', '\n', '\n'};
    if (id == 500) {
        *bytes = e_lead;
        return 1;
    }
    if (id == 501) {
        *bytes = e_tail;
        return 1;
    }
    if (id == 502) {   // (a token of several bytes, as the models have: ".\n\n")
        *bytes = dot_blank;
        return 3;
    }
    if (id >= 1000) {
        *bytes = NULL;
        return 0;
    }
    static uint8_t one[1];
    one[0] = (uint8_t)(id - 1);
    *bytes = one;
    return 1;
}

static int engine_run(MockEngine* e, const uint32_t* tokens, int n, int pos0, float temperature, unsigned sd,
                      uint32_t* next) {
    (void)sd;
    engine_calls++;
    if (engine_calls == fail_engine_at) {
        snprintf(e->error, sizeof(e->error), "mock GPU fault");
        return -1;
    }
    if (prompt_phase) {   // the prompt, in pieces: from 0, or from where a restored state left it
        if (pos0 == 0) next_pos = 0;
        if (restored_at == -2) restored_at = pos0, next_pos = pos0;
        prompt_len_seen += n, first_temp = temperature, prompt_last = tokens[n - 1];
        now_t += tok_secs * n;
        for (int k = 0; k < n; k++) prompt_hash = prompt_hash * 31 + tokens[k];
    } else {
        if (n > 1) close_fed++;
        fed += n;
    }
    last_temp = temperature;
    if (pos0 != next_pos) pos_errors++;
    if (pos0 + n > e->ctx_limit) ctx_errors++;
    next_pos += n;
    if (prompt_phase) *next = script_k < script_len ? script[script_k] : IM_END;   // (taken when the reply begins)
    else if (script_k < script_len) *next = script[script_k++];
    else *next = IM_END;
    m_touch(e, pos0, n);
    for (int k = 0; k < n; k++) m_feed(tokens[k], pos0 + k);
    if (model_on) *next = m_draw(pos0 + n - 1, temperature, sd);
    return 0;
}

// as engine_spec.inc: tok goes in at pos0, up to max_new - 1 tokens of the draft are kept, and the next one is drawn
static int spec_active(const MockEngine* e) {
    (void)e;
    return spec_on;
}
static int engine_spec_step(MockEngine* e, uint32_t tk, int pos0, float temperature, unsigned sd, int max_new,
                            uint32_t* out, int* n_out, uint32_t* next) {
    (void)tk;
    (void)sd;
    last_temp = temperature;
    engine_calls++;
    if (engine_calls == fail_engine_at) {
        snprintf(e->error, sizeof(e->error), "mock GPU fault");
        return -1;
    }
    int k = 0;
    // as engine_spec27.inc: rows pos0 .. pos0 + K checked (written), row r drawn with seed + r, no special token drafted
    m_touch(e, pos0, 1 + (spec_keep < max_new - 1 ? spec_keep : max_new - 1));
    m_feed(tk, pos0);
    if (model_on) {
        uint32_t d = m_draw(pos0, temperature, sd);
        while (k < spec_keep && k < max_new - 1 && d < 1000) {
            out[k] = d;
            m_feed(d, pos0 + 1 + k);
            k++;
            d = m_draw(pos0 + k, temperature, sd + (unsigned)k);
        }
        *n_out = k;
        if (pos0 != next_pos) pos_errors++;
        if (pos0 + 1 + k > e->ctx_limit) ctx_errors++;
        next_pos += 1 + k;
        fed += 1 + k;
        *next = d;
        return 0;
    }
    while (k < spec_keep && k < max_new - 1 && script_k < script_len) out[k++] = script[script_k++];
    for (int i = 0; i < k; i++) m_feed(out[i], pos0 + 1 + i);
    *n_out = k;
    if (pos0 != next_pos) pos_errors++;
    if (pos0 + 1 + k > e->ctx_limit) ctx_errors++;
    next_pos += 1 + k;
    fed += 1 + k;
    if (script_k < script_len) *next = script[script_k++];
    else *next = IM_END;
    return 0;
}

static int caches_freed;   // (ui.c's: the modal screens' copies given back, before a request is read once more)
static void ui_free_caches(void) { caches_freed++; }

// ---- logprobs: the rows of the last draw (engine.h lp_*), with mock logits ------------------------------------------
// Every draw remembers the token each of its rows drew and the position it was drawn after; a row's logits are a hash
// of that position over LP_VOCAB ids, with the token drawn there well ahead. engine_logprobs computes the numbers from
// them with chat/logprob.h, in pieces, as the engine does (test_logprobs_math checks that math on its own).
#include "logprob.h"
#define LP_VOCAB 1100
static uint32_t lp_tok[9];
static int lp_at[9], lp_n;
static int lp_none;              // no exact number (the 27B without its second block): engine_logprobs gives -1
static int lp_calls, lp_wrong;   // calls, and calls for a row that did not draw that token
static void lp_logits(int at, uint32_t tok, float* x) {
    for (int i = 0; i < LP_VOCAB; i++) x[i] = (float)(m_mix((uint32_t)at * 2654435761u, (uint32_t)i) >> 8) / 16777216.0f * 8 - 4;
    if (tok < LP_VOCAB) x[tok] = 6.0f;
}
static int engine_run_lp(MockEngine* e, const uint32_t* tokens, int n, int pos0, float temperature, unsigned sd,
                         uint32_t* next) {
    int r = engine_run(e, tokens, n, pos0, temperature, sd, next);
    lp_n = r ? 0 : 1, lp_tok[0] = *next, lp_at[0] = pos0 + n - 1;
    return r;
}
static int engine_spec_step_lp(MockEngine* e, uint32_t tk, int pos0, float temperature, unsigned sd, int max_new,
                               uint32_t* out, int* n_out, uint32_t* next) {
    int r = engine_spec_step(e, tk, pos0, temperature, sd, max_new, out, n_out, next);
    lp_n = r ? 0 : *n_out + 1;
    for (int i = 0; i < lp_n; i++) lp_tok[i] = i < *n_out ? out[i] : *next, lp_at[i] = pos0 + i;
    return r;
}
#define engine_run engine_run_lp
#define engine_spec_step engine_spec_step_lp
static int engine_logprobs(MockEngine* e, int k, uint32_t token, int top, float* logprob, uint32_t* top_ids,
                           float* top_lps, int* n_top) {
    (void)e;
    lp_calls++;
    if (lp_none) return -1;
    if (k < 0 || k >= lp_n || lp_tok[k] != token) {
        lp_wrong++;
        return -1;
    }
    float x[LP_VOCAB];
    lp_logits(lp_at[k], token, x);
    LpAcc a;
    lp_begin(&a, token, top);
    for (int i = 0; i < LP_VOCAB; i += 256) lp_piece(&a, x + i, LP_VOCAB - i < 256 ? LP_VOCAB - i : 256, (uint32_t)i);
    int nt = lp_end(&a, logprob, top_ids, top_lps);
    if (nt < 0) return -1;
    *n_top = nt;
    return 0;
}
static int lp_ends;   // engine_logprobs_end calls: one at the end of each reply that asked for logprobs
static size_t lp_end_wire;   // ... and what had been sent by the last one
static int lp_end_done;      // ... whether a stream's [DONE] was among it
static void engine_logprobs_end(MockEngine* e, char* line, int size) {
    (void)e;
    lp_ends++;
    lp_end_wire = wire_n, lp_end_done = strstr(wire, "data: [DONE]") != NULL;
    snprintf(line, size, "mock");
}

// Allocations of api_proto.c and api_run.inc: the fail_alloc_at-th one fails (0: none)
static int fail_alloc_at, alloc_n;
static int alloc_fails(void) { return fail_alloc_at && ++alloc_n == fail_alloc_at; }
static void* test_malloc(size_t n) { return alloc_fails() ? NULL : malloc(n); }
static void* test_realloc(void* p, size_t n) { return alloc_fails() ? NULL : realloc(p, n); }
#define malloc(n) test_malloc(n)
#define realloc(p, n) test_realloc(p, n)
#include "api_proto.c"
#include "api_run.inc"
#undef malloc
#undef realloc

// ---- test helpers --------------------------------------------------------------------------------------------------
static int fails, checks;
#define CHECK(c)                                                              \
    do {                                                                      \
        checks++;                                                             \
        if (!(c)) {                                                           \
            fails++;                                                          \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);               \
        }                                                                     \
    } while (0)

static void run_job(const char* body, const uint32_t* sc, int sc_len) {
    memset(wire, 0, sizeof(wire));
    wire_n = 0;
    script = sc;
    script_len = sc_len;
    script_k = 0;
    engine_calls = 0;
    fed = 0;
    close_fed = 0;
    saves = restores = 0, restored_at = -1;
#ifndef GARLIC_27B
    pin_saves = pin_loads = 0;
#endif
    ApiJob job;
    memset(&job, 0, sizeof(job));
    job.body = (char*)body;
    job.body_len = strlen(body);
    job.fd = 7;
    api_job(&job);
}

static const char* body_of(const char* w) {
    const char* b = strstr(w, "\r\n\r\n");
    return b ? b + 4 : w;
}

// The id of the last reply's i-th tool call: "call_", the reply's id after "chatcmpl-", "_i".
static const char* call_id(int i) {
    static char out[64];
    const char* p = strstr(wire, "\"id\":\"chatcmpl-");
    const char* q = p ? strchr(p + 15, '"') : NULL;
    if (!q) return "?";
    snprintf(out, sizeof(out), "call_%.*s_%d", (int)(q - p - 15), p + 15, i);
    return out;
}

// The error message of the last answer (empty if none).
static const char* error_message(void) {
    static char out[1024];
    const char* m = strstr(wire, "\"error\":{\"message\":\"");
    const char* e = m ? strstr(m, "\",\"type\"") : NULL;
    out[0] = 0;
    long k = (long)strlen("\"error\":{\"message\":\"");
    if (m && e && e - m - k < (long)sizeof(out)) snprintf(out, sizeof(out), "%.*s", (int)(e - m - k), m + k);
    return out;
}

// 1 if text begins with head
static int starts(const char* text, const char* head) { return strncmp(text, head, strlen(head)) == 0; }

// 1 if text has word in it, in any case
static int has_word(const char* text, const char* word) {
    size_t n = strlen(word);
    for (const char* p = text; *p; p++) {
        size_t i = 0;
        while (i < n && p[i] && (p[i] | 32) == word[i]) i++;
        if (i == n) return 1;
    }
    return 0;
}

static void test_completion(void) {
    static const uint32_t sc[] = {'H' + 1, 'o' + 1, 'l' + 1, 'a' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":10}", sc, 4);
    CHECK(strncmp(wire, "HTTP/1.1 200 OK\r\nContent-Type: application/json", 46) == 0);
    CHECK(strstr(wire, "\"content\":\"Hola\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") != NULL);
    // prompt (one id per byte in the mock): <im_start> "user" "\n" "hi" <im_end> "\n" = 10;
    // <im_start> "assistant\n" = 11; <think> "\n\n" </think> "\n\n" = 6 (Qwen3.5 without thinking). Total 27.
    CHECK(prompt_len_seen == 27);
    CHECK(strstr(wire, "\"prompt_tokens\":27") != NULL);
    CHECK(strstr(wire, "\"completion_tokens\":4") != NULL);
    CHECK(pos == 0 && msgs_cleared >= 1);
}

static void test_length(void) {
    static const uint32_t sc[] = {'H' + 1, 'e' + 1, 'l' + 1, 'l' + 1, 'o' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":3}", sc, 5);
    CHECK(strstr(wire, "\"content\":\"Hel\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") != NULL);
    CHECK(strstr(wire, "\"completion_tokens\":3") != NULL);
}

static void test_stream(void) {
    static const uint32_t sc[] = {'A' + 1, 500, 501, 'B' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true}", sc, 4);
    CHECK(strstr(wire, "Content-Type: text/event-stream") != NULL);
    const char* role = strstr(wire, "\"delta\":{\"role\":\"assistant\"}");
    CHECK(role != NULL);
    CHECK(strstr(wire, "\"content\":\"A\"") != NULL);
    // the split é arrives as one event, whole
    CHECK(strstr(wire, "\"content\":\"\xc3\xa9\"") != NULL);
    CHECK(strstr(wire, "\"content\":\"B\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") != NULL);
    CHECK(strstr(wire, "data: [DONE]\n\n") != NULL);
    CHECK(strstr(wire, "data: [DONE]\n\n") > strstr(wire, "\"finish_reason\":\"stop\""));
    CHECK(strstr(body_of(wire), "\"content\":\"\xc3\xa9\"") != NULL);
}

static void test_errors(void) {
    int cleared = msgs_cleared, begun = chat_begun;
    run_job("{\"messages\":[]}", NULL, 0);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0);
    CHECK(strstr(wire, "\"type\":\"invalid_request_error\"") != NULL);

    eng.ctx_limit = 100;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":200}", NULL, 0);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0);
    CHECK(strstr(wire, "context_length_exceeded") != NULL);
    // as OpenAI words it, so clients read the window and the prompt's size from it
    CHECK(!strcmp(error_message(), "This model's maximum context length is 100 tokens. However, you requested 226 tokens "
                                   "(26 in the messages, 200 in the completion). Please reduce the length of the "
                                   "messages or completion."));
    eng.ctx_limit = 4096;
    CHECK(msgs_cleared == cleared && chat_begun == begun);   // a refused request leaves the conversation on screen

    static const uint32_t sc[] = {'A' + 1};
    fail_engine_at = 1;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", sc, 1);
    fail_engine_at = -1;
    CHECK(strncmp(wire, "HTTP/1.1 500", 12) == 0);
    CHECK(strstr(wire, "mock GPU fault") != NULL);
    CHECK(pos == 0);
}

static void test_stream_error(void) {
    static const uint32_t sc[] = {'A' + 1, 'B' + 1};
    fail_engine_at = 2;   // the second step (after the first token) fails
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true}", sc, 2);
    fail_engine_at = -1;
    CHECK(strstr(wire, "\"message\":\"mock GPU fault\"") != NULL);
    CHECK(strstr(wire, "data: [DONE]") == NULL);   // a failed stream does not pretend to finish
}

static void test_client_gone(void) {
    // the header and the role event go out; the client leaves before the first text event
    static const uint32_t sc[] = {'A' + 1, 'B' + 1, 'C' + 1};
    memset(wire, 0, sizeof(wire));
    wire_n = 0;
    sends_left = 2;
    script = sc;
    script_len = 3;
    script_k = 0;
    engine_calls = 0;
    ApiJob job;
    memset(&job, 0, sizeof(job));
    const char* body = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true}";
    job.body = (char*)body;
    job.body_len = strlen(body);
    job.fd = 7;
    api_job(&job);
    sends_left = -1;
    CHECK(engine_calls == 1);                       // the prefill only: no more tokens for a client that left
    CHECK(strstr(wire, "data: [DONE]") == NULL);
    CHECK(pos == 0);

    // a request that waited in line, whose client left before its turn: the model does not read it at all
    int begun = chat_begun;
    client_left = 1;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", sc, 3);
    client_left = 0;
    CHECK(engine_calls == 0 && wire_n == 0 && chat_begun == begun);

    // a whole reply (nothing is sent until it ends) whose client closes the connection meanwhile: seen within
    // API_LOOK tokens, and nothing more is written; the same in a tool call that is streamed
    static uint32_t many[400];
    for (int i = 0; i < 400; i++) many[i] = 'a' + 1;
    gone_after = 40;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", many, 400);
    CHECK(fed >= 40 && fed <= 40 + API_LOOK + 3 && wire_n == 0);
    static uint32_t call[400];
    int k = 0;
    call[k++] = TOOL_CALL;
    while (k < 400) call[k++] = 'a' + 1;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true,"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]}", call, 400);
    CHECK(fed >= 40 && fed <= 40 + API_LOOK + 3 && strstr(wire, "data: [DONE]") == NULL);
    gone_after = -1;
    CHECK(pos == 0);
}

// Several tokens per step: the reply is the same, in fewer steps, and never past max_tokens.
static void test_spec(void) {
    if (!spec_on) return;
    static const uint32_t sc[] = {'H' + 1, 'o' + 1, 'l' + 1, 'a' + 1, ' ' + 1, 'P' + 1, 'S' + 1, '4' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":64}", sc, 8);
    CHECK(strstr(wire, "\"content\":\"Hola PS4\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") != NULL);
    CHECK(strstr(wire, "\"completion_tokens\":8") != NULL);
    CHECK(engine_calls == 1 + 3);   // the prompt, then H + ol, a + " P", S + 4 (8 steps one token at a time)
    CHECK(fed == 8);

    spec_keep = 8;   // the draft would keep more than max_tokens allows
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}", sc, 8);
    spec_keep = 2;
    CHECK(strstr(wire, "\"content\":\"Hola\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") != NULL);
    CHECK(strstr(wire, "\"completion_tokens\":4") != NULL);
    CHECK(fed == 4);   // the model read what was written, nothing more

    // a draft never holds the end of the turn; if one did, the reply would end there all the same
    static const uint32_t end_in_draft[] = {'A' + 1, 'B' + 1, IM_END, 'C' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", end_in_draft, 4);
    CHECK(strstr(wire, "\"content\":\"AB\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") != NULL);
    CHECK(strstr(wire, "\"completion_tokens\":2") != NULL);
}

// Circle on the controller: the reply ends there, cut short as by max_tokens, and the client gets what was written.
static void test_stop(void) {
    static const uint32_t sc[] = {'A' + 1, 'B' + 1, 'C' + 1, 'D' + 1, 'E' + 1, 'F' + 1};
    stop_at = 2;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", sc, 6);
    // one token per step stops at "AB"; with the MTP head the first step had already given "BCD" (B, C kept; D drawn)
    CHECK(strstr(wire, spec_on ? "\"content\":\"ABCD\"" : "\"content\":\"AB\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") != NULL);
    CHECK(strstr(wire, "HTTP/1.1 200 OK") != NULL);

    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true}", sc, 6);
    stop_at = -1;
    CHECK(strstr(wire, "\"content\":\"A\"") != NULL);
    CHECK(strstr(wire, "\"content\":\"F\"") == NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") != NULL);
    CHECK(strstr(wire, "data: [DONE]\n\n") != NULL);   // the stream closes as usual
    CHECK(pos == 0);
}

// The prompt's limit is counted in tokens, and nothing is ever written past api_ids.
static char big[API_IDS + 16384];
static const char* long_body(int text_bytes, int empty_messages, int max_tokens) {
    size_t n = (size_t)sprintf(big, "{\"messages\":[{\"role\":\"user\",\"content\":\"");
    memset(big + n, 'x', (size_t)text_bytes);
    n += (size_t)text_bytes;
    n += (size_t)sprintf(big + n, "\"}");
    for (int i = 0; i < empty_messages; i++) n += (size_t)sprintf(big + n, ",{\"role\":\"user\"}");
    sprintf(big + n, "],\"max_tokens\":%d}", max_tokens);
    return big;
}

static void test_long_prompt(void) {
    int cleared = msgs_cleared, begun = chat_begun;
    // many messages without text after a long one: once more ids than api_ids holds (it used to write past it)
    run_job(long_body(API_IDS - 1768, 509, 1), NULL, 0);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0);
    CHECK(strstr(wire, "context_length_exceeded") != NULL);
    char over[96];
    snprintf(over, sizeof(over), "However, your messages take more than %d tokens.", API_IDS - API_TAIL);
    CHECK(strstr(error_message(), over) != NULL);
    CHECK(engine_calls == 0);
    CHECK(msgs_cleared == cleared && chat_begun == begun);

    // more than the old 15000 bytes of text is fine while the tokens fit the context
    static const uint32_t sc[] = {'O' + 1, 'K' + 1};
    eng.ctx_limit = API_IDS;
    run_job(long_body(15500, 0, 2), sc, 2);
    CHECK(strncmp(wire, "HTTP/1.1 200 OK", 15) == 0);
    // <im_start> "user" "\n" 15500 bytes <im_end> "\n" = 15508, and the assistant's turn 17 (see test_completion)
    CHECK(prompt_len_seen == 15525);
    CHECK(strstr(wire, "\"content\":\"OK\"") != NULL);

    // text that does not fit the ids at all (the encoder stops at the limit: never a cut prompt)
    run_job(long_body(API_IDS + 16, 0, 1), NULL, 0);
    CHECK(strstr(wire, "context_length_exceeded") != NULL);
    eng.ctx_limit = 4096;

    // a malformed message is not called too long
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":5}]}", NULL, 0);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0);
    CHECK(strstr(wire, "invalid_body") != NULL);
    CHECK(strstr(wire, "context_length_exceeded") == NULL);
}

// A whole reply cut by max_tokens between the two halves of "é" ends before it: the JSON stays valid UTF-8.
static void test_cut_char(void) {
    static const uint32_t sc[] = {'a' + 1, 500, 501};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":2}", sc, 3);
    CHECK(strstr(wire, "\"content\":\"a\"") != NULL);
    CHECK(strchr(body_of(wire), '\xc3') == NULL);
    CHECK(strstr(wire, "\"completion_tokens\":2") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") != NULL);

    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":3}", sc, 3);   // whole: kept
    CHECK(strstr(wire, "\"content\":\"a\xc3\xa9\"") != NULL);
}

// ---- reasoning -----------------------------------------------------------------------------------------------------
// The model reasons "ab", closes </think> itself, writes a blank line and answers "OK".
static const uint32_t think_sc[] = {'a' + 1, 'b' + 1, THINK_END, '\n' + 1, '\n' + 1, 'O' + 1, 'K' + 1};
#define THINK_SC_LEN 7

static void test_think_request(void) {
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":0.2,"
            "\"chat_template_kwargs\":{\"enable_thinking\":true}}", think_sc, THINK_SC_LEN);
    CHECK(strstr(wire, "\"content\":\"OK\",\"reasoning_content\":\"ab\"") != NULL);
    // the messages (10, see test_completion), then <im_start> "assistant\n" <think> "\n" = 13
    CHECK(prompt_len_seen == 23 && prompt_last == '\n' + 1);
    CHECK(strstr(wire, "\"completion_tokens\":4,") != NULL);   // the answer's 2 and the reasoning's 2
    CHECK(strstr(wire, "\"reasoning_tokens\":2") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") != NULL);
    CHECK(first_temp == THINK_T && last_temp > 0.19f && last_temp < 0.21f);   // reasons at THINK_T, answers at 0.2
    CHECK(close_fed == 0);   // closed by the model: no closing sentence

    // max_tokens counts the answer only
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1,\"think\":true}", think_sc,
            THINK_SC_LEN);
    CHECK(strstr(wire, "\"content\":\"O\",\"reasoning_content\":\"ab\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") != NULL);
}

// Who decides: the message's /think or /no_think, then the request, then the console (R3).
static void test_think_who(void) {
    think_on = 0;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi /think\"}]}", think_sc, THINK_SC_LEN);
    CHECK(prompt_len_seen == 23);   // " /think" is not in the prompt
    CHECK(strstr(wire, "\"reasoning_content\":\"ab\"") != NULL);

    think_on = 1;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", think_sc, THINK_SC_LEN);
    CHECK(prompt_len_seen == 23 && strstr(wire, "\"reasoning_content\":\"ab\"") != NULL);

    static const uint32_t plain[] = {'O' + 1, 'K' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi /no_think\"}]}", plain, 2);
    CHECK(prompt_len_seen == 27 && strstr(wire, "\"content\":\"OK\"}") != NULL);
    CHECK(strstr(wire, "reasoning") == NULL);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"chat_template_kwargs\":{\"enable_thinking\":false}}",
            plain, 2);
    CHECK(prompt_len_seen == 27 && strstr(wire, "reasoning") == NULL);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi /think\"}],\"reasoning_effort\":\"none\"}", think_sc,
            THINK_SC_LEN);
    CHECK(prompt_len_seen == 23);   // (the message's switch wins)
    think_on = 0;

    // an earlier message's switch is not this reply's
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"a /think\"},{\"role\":\"assistant\",\"content\":\"b\"},"
            "{\"role\":\"user\",\"content\":\"c\"}]}", plain, 2);
    CHECK(strstr(wire, "reasoning") == NULL);
}

static void test_think_stream(void) {
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"think\":true}", think_sc,
            THINK_SC_LEN);
    const char* ra = strstr(wire, "\"delta\":{\"reasoning_content\":\"a\"}");
    const char* rb = strstr(wire, "\"delta\":{\"reasoning_content\":\"b\"}");
    const char* co = strstr(wire, "\"delta\":{\"content\":\"O\"}");
    CHECK(ra && rb && co && ra < rb && rb < co);
    CHECK(strstr(wire, "\"content\":\"\\n\"") == NULL);   // the blank line after the reasoning is not sent
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") != NULL);
    CHECK(strstr(wire, "data: [DONE]\n\n") != NULL);
}

// The reasoning reaches its cap: Qwen's closing sentence and </think> are fed, and the answer follows.
static void test_think_cut(void) {
    static uint32_t sc[66];
    for (int i = 0; i < 65; i++) sc[i] = 'x' + 1;
    sc[65] = 'Y' + 1;
    think_cap = 64;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"think\":true}", sc, 66);
    think_cap = 1024;
    static char want[128];
    memcpy(want, "\"content\":\"Y\",\"reasoning_content\":\"", 36);
    memset(want + 36, 'x', 64);
    strcpy(want + 100, "\"");
    CHECK(strstr(wire, want) != NULL);   // the 64 tokens of the cap; the 65th is not written
    CHECK(close_fed == 1);
    CHECK(strstr(wire, "\"reasoning_tokens\":64") != NULL);
}

// Little room left in the context: the reply comes without reasoning rather than not at all.
static void test_think_room(void) {
    static const uint32_t plain[] = {'O' + 1, 'K' + 1};
    eng.ctx_limit = 150;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":10,\"think\":true}", plain, 2);
    eng.ctx_limit = 4096;
    CHECK(prompt_len_seen == 27 && strstr(wire, "\"content\":\"OK\"}") != NULL);
}

// Reasoning a client sends back inside an earlier assistant message is not read again.
static void test_think_history(void) {
    static const uint32_t plain[] = {'O' + 1, 'K' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"q\"},"
            "{\"role\":\"assistant\",\"content\":\"<think>\\nlong reasoning\\n</think>\\n\\nA\"},"
            "{\"role\":\"user\",\"content\":\"r\"}]}", plain, 2);
    // user "q" 9, assistant "A" 14, user "r" 9, the assistant's turn 17
    CHECK(prompt_len_seen == 49);
}

// ---- tools ---------------------------------------------------------------------------------------------------------
// The last prompt as text: one byte per id, the special ones as <S:offset from <|im_start|>> (0 = <|im_start|>).
static const char* prompt_text(int n) {
    static char out[1 << 15];
    size_t k = 0;
    for (int i = 0; i < n && k + 16 < sizeof(out); i++) {
        uint32_t t = api_ids[i];
        if (t >= IM_START) k += (size_t)snprintf(out + k, sizeof(out) - k, "<S:%u>", t - IM_START);
        else out[k++] = (char)(t - 1);
    }
    out[k] = 0;
    return out;
}

// A scripted reply: text (one id per byte), with "@" for <tool_call> and "#" for </tool_call>.
static uint32_t reply_sc[512];
static int reply_of(const char* s) {
    int n = 0;
    for (; *s && n < 512; s++) reply_sc[n++] = *s == '@' ? TOOL_CALL : *s == '#' ? TOOL_CALL_END : (uint8_t)*s + 1u;
    return n;
}

#define WEATHER_TOOL                                                                                            \
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Weather now\","   \
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"days\":{\"type\":\"integer\"}}," \
    "\"required\":[\"city\"]}}}]"
#define WEATHER_CALL "@\n<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n#"

static void test_tools(void) {
    int k = reply_of(WEATHER_CALL);
    run_job("{\"messages\":[{\"role\":\"system\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"Weather?\"}],"
            WEATHER_TOOL "}", reply_sc, k);
    // the tools in the system message, as the chat template writes them, with the request's own system text after
    const char* p = prompt_text(prompt_len_seen);
    CHECK(strncmp(p, "<S:0>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
                     "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\"", 107) == 0);
    CHECK(strstr(p, "</IMPORTANT>\n\nBe brief.<S:1>\n<S:0>user\nWeather?<S:1>\n<S:0>assistant\n") != NULL);
    // the call, in OpenAI's form: integer arguments as numbers, content null
    char want[512];
    snprintf(want, sizeof(want), "\"content\":null,\"tool_calls\":[{\"id\":\"%s\",\"type\":\"function\",\"function\":"
             "{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Lima\\\",\\\"days\\\":3}\"}}]", call_id(1));
    CHECK(strstr(wire, want) != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"tool_calls\"") != NULL);
    char first_id[64];
    snprintf(first_id, sizeof(first_id), "%s", call_id(1));

    // streamed: the words before the call go out, the call's text does not, the call comes whole at the end
    k = reply_of("Checking.\n\n" WEATHER_CALL);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]," WEATHER_TOOL ",\"stream\":true}", reply_sc, k);
    CHECK(strstr(wire, "\"delta\":{\"content\":\"C\"}") != NULL);
    CHECK(strstr(wire, "function=") == NULL);
    CHECK(strstr(wire, "\"content\":\"\\n") == NULL);   // (the blank line before the call is not sent: as a whole reply)
    snprintf(want, sizeof(want), "\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"%s\",\"type\":\"function\","
             "\"function\":{\"name\":\"get_weather\"", call_id(1));
    CHECK(strstr(wire, want) != NULL);
    CHECK(strcmp(call_id(1), first_id) != 0 && strncmp(first_id, "call_", 5) == 0);   // (another reply, another id)
    CHECK(strstr(wire, "\"finish_reason\":\"tool_calls\"") != NULL && strstr(wire, "data: [DONE]") != NULL);

    // a reply without a call is a plain answer, even with tools
    static const uint32_t plain[] = {'O' + 1, 'K' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL "}", plain, 2);
    CHECK(strstr(wire, "\"content\":\"OK\"}") != NULL && strstr(wire, "\"finish_reason\":\"stop\"") != NULL);

    // tool_choice "none": no tools in the prompt
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL ",\"tool_choice\":\"none\"}", plain, 2);
    CHECK(prompt_len_seen == 27);
}

// The results of a call go back to the model as Qwen's template writes them, after the call itself.
static void test_tool_results(void) {
    static const uint32_t plain[] = {'1' + 1, '8' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\","
            "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Lima\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"18 C\"},"
            "{\"role\":\"tool\",\"tool_call_id\":\"call_2\",\"content\":\"sunny\"}]," WEATHER_TOOL "}", plain, 2);
    const char* p = prompt_text(prompt_len_seen);
    // (the mock's <think> and </think> are <|im_start|> + 2 and + 3)
    CHECK(strstr(p, "<S:0>user\nWeather?<S:1>\n<S:0>assistant\n<S:2>\n\n<S:3>\n\n<S:13>\n<function=get_weather>\n"
                    "<parameter=city>\nLima\n</parameter>\n</function>\n<S:14><S:1>\n"
                    "<S:0>user\n<S:21>\n18 C\n<S:22>\n<S:21>\nsunny\n<S:22><S:1>\n<S:0>assistant\n") != NULL);
    CHECK(strstr(wire, "\"content\":\"18\"") != NULL);
}

// tool_choice naming a function: the reply begins with its call, and the rest of the call is read with it.
static void test_tool_choice(void) {
    int k = reply_of("<parameter=city>\nCusco\n</parameter>\n</function>\n#");
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]," WEATHER_TOOL ","
            "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}}", reply_sc, k);
    const char* p = prompt_text(prompt_len_seen);
    CHECK(strstr(p, "<S:0>assistant\n<S:2>\n\n<S:3>\n\n<S:13>\n<function=get_weather>\n") != NULL);
    CHECK(strstr(wire, "\"arguments\":\"{\\\"city\\\":\\\"Cusco\\\"}\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"tool_calls\"") != NULL);
}

// ---- what agent clients send and expect ------------------------------------------------------------------------------
// stream_options.include_usage: the stream ends with a chunk of usage (no choices) before [DONE].
static void test_usage(void) {
    static const uint32_t sc[] = {'O' + 1, 'K' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,"
            "\"stream_options\":{\"include_usage\":true}}", sc, 2);
    const char* fin = strstr(wire, "\"finish_reason\":\"stop\"");
    const char* use = strstr(wire, "data: {\"id\":\"chatcmpl-");
    while (use && strstr(use + 1, "data: {\"id\":\"chatcmpl-")) use = strstr(use + 1, "data: {\"id\":\"chatcmpl-");
    const char* done = strstr(wire, "data: [DONE]\n\n");
    CHECK(fin && use && done && fin < use && use < done);   // (the last chunk)
    CHECK(use && strstr(use, "\"choices\":[],\"usage\":{\"prompt_tokens\":27,\"completion_tokens\":2,"
                             "\"total_tokens\":29,\"prompt_tokens_details\":{\"cached_tokens\":0}}}"
                             "\n\ndata: [DONE]") == strstr(use, "\"choices\""));
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}", sc, 2);
    CHECK(strstr(wire, "usage") == NULL);   // (not asked for)
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,"
            "\"stream_options\":{\"include_usage\":false}}", sc, 2);
    CHECK(strstr(wire, "\"usage\"") == NULL && strstr(wire, "data: [DONE]\n\n") != NULL);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"think\":true,"
            "\"stream_options\":{\"include_usage\":true}}", think_sc, THINK_SC_LEN);
    CHECK(strstr(wire, "\"choices\":[],\"usage\":{\"prompt_tokens\":23,\"completion_tokens\":4,\"total_tokens\":27,"
                       "\"prompt_tokens_details\":{\"cached_tokens\":0},"
                       "\"completion_tokens_details\":{\"reasoning_tokens\":2}}}") != NULL);
}

// Without max_tokens the answer may use the rest of the context window: a long reply is not cut at 512 tokens.
static void test_default_max(void) {
    static uint32_t sc[700];
    for (int i = 0; i < 700; i++) sc[i] = 'a' + 1 + i % 26;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", sc, 700);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") && strstr(wire, "\"completion_tokens\":700,"));
    eng.ctx_limit = 100;   // up to the end of the context: 27 tokens of prompt, 71 of answer (and 2 to spare)
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", sc, 700);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") && strstr(wire, "\"completion_tokens\":71,"));
    // a prompt that leaves no room says so, with its size
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"0123456789012345678901234567890123456789012345678901234567"
            "89012345678901234567890123456789\"}]}", sc, 700);
    CHECK(strstr(wire, "context_length_exceeded") != NULL);
    CHECK(!strcmp(error_message(), "This model's maximum context length is 100 tokens. However, your messages take "
                                   "115 tokens. Please reduce the length of the messages."));
    eng.ctx_limit = 4096;

    // reasoning starts only with API_ANSWER_MIN left for the answer
    think_on = 1;
    eng.ctx_limit = 700;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", think_sc, THINK_SC_LEN);
    CHECK(prompt_len_seen == 27 && strstr(wire, "reasoning") == NULL);
    // with room for it: and when it ends early, the answer has what it did not use (625 tokens without that)
    static uint32_t long_think[705];
    memcpy(long_think, think_sc, 5 * sizeof(uint32_t));   // "ab", </think>, the blank line
    for (int i = 5; i < 705; i++) long_think[i] = 'z' + 1;
    eng.ctx_limit = 900;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", long_think, 705);
    CHECK(prompt_len_seen == 23 && strstr(wire, "\"reasoning_content\":\"ab\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") && strstr(wire, "\"completion_tokens\":702,"));
    eng.ctx_limit = 4096;
    think_on = 0;
}

// Tools and messages that do not fit: the numbers, and the tools' share, without the words "tool" or "function".
static void test_tools_too_long(void) {
    int cleared = msgs_cleared;
    eng.ctx_limit = 400;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]," WEATHER_TOOL ",\"max_tokens\":10}", NULL, 0);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0 && strstr(wire, "\"code\":\"context_length_exceeded\""));
    const char* m = error_message();
    CHECK(starts(m, "This model's maximum context length is 400 tokens. However, you requested "));
    CHECK(strstr(m, " in the messages, 10 in the completion). The schema sent with the request takes ") != NULL);
    CHECK(!has_word(m, "tool") && !has_word(m, "function"));
    eng.ctx_limit = 4096;
    CHECK(msgs_cleared == cleared && engine_calls == 0);
}

// What an agent client sends: a developer message, an assistant turn of calls without content, the results, tools
// and tool_choice "auto", streamed with usage.
static void test_agent_history(void) {
    int k = reply_of("Done: 18 C.");
    run_job("{\"model\":\"Qwen3.5-9B\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"messages\":["
            "{\"role\":\"developer\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"Weather?\"},"
            "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call_9\",\"type\":\"function\",\"function\":"
            "{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Lima\\\",\\\"days\\\":2}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"call_9\",\"content\":\"18 C\"}]," WEATHER_TOOL ",\"tool_choice\":\"auto\"}",
            reply_sc, k);
    const char* p = prompt_text(prompt_len_seen);
    CHECK(starts(p, "<S:0>system\n# Tools\n\n"));   // (the developer message goes with the tools)
    CHECK(strstr(p, "</IMPORTANT>\n\nBe brief.<S:1>\n<S:0>user\nWeather?<S:1>\n<S:0>assistant\n<S:2>\n\n<S:3>\n\n"
                    "<S:13>\n<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n<parameter=days>\n2\n"
                    "</parameter>\n</function>\n<S:14><S:1>\n<S:0>user\n<S:21>\n18 C\n<S:22><S:1>\n") != NULL);
    CHECK(strstr(wire, "\"delta\":{\"content\":\"D\"}") != NULL && strstr(wire, "\"finish_reason\":\"stop\""));
    CHECK(strstr(wire, "\"choices\":[],\"usage\":{\"prompt_tokens\":") != NULL && strstr(wire, "data: [DONE]"));

    // developer without tools: a system turn of its own
    static const uint32_t plain[] = {'O' + 1, 'K' + 1};
    run_job("{\"messages\":[{\"role\":\"developer\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"Hi\"}]}",
            plain, 2);
    CHECK(starts(prompt_text(prompt_len_seen), "<S:0>system\nBe brief.<S:1>\n<S:0>user\nHi<S:1>\n"));

    // calls an assistant message cannot have: said apart from a malformed message
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"},{\"role\":\"assistant\",\"tool_calls\":"
            "[{\"type\":\"function\",\"function\":{}}]},{\"role\":\"tool\",\"content\":\"x\"}]," WEATHER_TOOL "}", plain, 2);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0 && strstr(wire, "invalid_body"));
    CHECK(strstr(error_message(), "An assistant message's 'tool_calls' are malformed") != NULL);
}

// tool_choice "required": the reply begins with a call, and the model writes which function; parallel_tool_calls
// false keeps only the first of several calls.
static void test_tool_choice_more(void) {
    int k = reply_of("get_weather>\n<parameter=city>\nLima\n</parameter>\n</function>\n#");
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL ",\"tool_choice\":\"required\","
            "\"stream\":true}", reply_sc, k);
    CHECK(strstr(prompt_text(prompt_len_seen), "<S:0>assistant\n<S:2>\n\n<S:3>\n\n<S:13>\n<function=") != NULL);
    CHECK(strstr(wire, "\"delta\":{\"content\"") == NULL);   // (nothing of the call as text)
    CHECK(strstr(wire, "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Lima\\\"}\"}") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"tool_calls\"") != NULL);

    k = reply_of(WEATHER_CALL "\n" WEATHER_CALL);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL "}", reply_sc, k);
    CHECK(strstr(wire, call_id(2)) != NULL);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL ",\"parallel_tool_calls\":false}",
            reply_sc, k);
    CHECK(strstr(wire, call_id(1)) != NULL && strstr(wire, call_id(2)) == NULL);
}

// A big agent request: 100 tools, a long conversation and more JSON values than the first pool holds. The reply's
// call is read with the schemas (an integer argument as a number), with the request read again at the end.
static char agent_big[80000];
static void test_big_agent_request(void) {
    size_t n = (size_t)sprintf(agent_big, "{\"meta\":[0");
    for (int i = 0; i < 5000; i++) n += (size_t)sprintf(agent_big + n, ",0");
    n += (size_t)sprintf(agent_big + n, "],\"messages\":[");
    for (int i = 0; i < 200; i++)
        n += (size_t)sprintf(agent_big + n, "%s{\"role\":\"%s\",\"content\":\"m\"}", i ? "," : "", i % 2 ? "assistant" : "user");
    n += (size_t)sprintf(agent_big + n, ",{\"role\":\"user\",\"content\":\"go\"}],\"tools\":[");
    for (int i = 0; i < 100; i++)
        n += (size_t)sprintf(agent_big + n, "%s{\"type\":\"function\",\"function\":{\"name\":\"t%d\"%s}}", i ? "," : "", i,
                             i == 57 ? ",\"parameters\":{\"properties\":{\"n\":{\"type\":\"integer\"}}}" : "");
    sprintf(agent_big + n, "]}");
    int k = reply_of("@\n<function=t57>\n<parameter=n>\n42\n</parameter>\n</function>\n#");
    eng.ctx_limit = API_IDS;
    run_job(agent_big, reply_sc, k);
    eng.ctx_limit = 4096;
    CHECK(strncmp(wire, "HTTP/1.1 200 OK", 15) == 0);
    CHECK(strstr(wire, "\"name\":\"t57\",\"arguments\":\"{\\\"n\\\":42}\"") != NULL);
    CHECK(prompt_len_seen > 5000 && strstr(wire, "\"finish_reason\":\"tool_calls\""));
}

// ---- the kept state of the prompt's beginning -------------------------------------------------------------------------
// Room for the copy: the 27B's, a place for the park; the 9B's, the dictation's memory, with room for one state as on
// the console (one takes 50.27 of its 54.82 MiB), or for two (on 2)
static void snap_room(int on) {
#ifdef GARLIC_27B
    eng.park_reach = on ? 3072 : 0;
#else
    eng.asr.ws_end = on ? eng.asr.ws_begin + (on == 2 ? sizeof(m_ws) : engine_state_size(&eng) + 512) : 0;
#endif
}

static int cached_tokens_are(int n) {
    char expected[80];
    snprintf(expected, sizeof(expected), "\"prompt_tokens_details\":{\"cached_tokens\":%d}", n);
    return strstr(wire, expected) != NULL;
}

static void test_kept_state(int room) {
    static const uint32_t plain[] = {'O' + 1, 'K' + 1};
    snap_room(room);
    api_snap_n = 0;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", plain, 2);
    CHECK(prompt_len_seen == 27 && saves == 1 && restores == 0);
    CHECK(api_snap_n == 21);   // the messages (10) and <im_start> "assistant\n" (11)
    CHECK(cached_tokens_are(0));

    // the same conversation, one turn longer: read from the copy on
    const char* longer = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"OK\"},"
                         "{\"role\":\"user\",\"content\":\"more\"}]}";
    run_job(longer, plain, 2);
    CHECK(restores == 1 && restored_at == 21);
    CHECK(prompt_len_seen == 54 - 21);   // (user "hi" 10, assistant "OK" 15, user "more" 12, the assistant's turn 17)
    CHECK(api_snap_n == 48 && saves == 1);
    CHECK(strstr(wire, "\"content\":\"OK\"") != NULL);
    CHECK(strstr(wire, "\"usage\":{\"prompt_tokens\":54,\"completion_tokens\":2,\"total_tokens\":56,"
                       "\"prompt_tokens_details\":{\"cached_tokens\":21}}") != NULL);

    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"OK\"},"
            "{\"role\":\"user\",\"content\":\"more\"}],\"stream\":true,\"think\":true,"
            "\"stream_options\":{\"include_usage\":true}}", think_sc, THINK_SC_LEN);
    CHECK(restores == 1 && restored_at == 48 && prompt_len_seen == 2);
    CHECK(strstr(wire, "\"choices\":[],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":4,\"total_tokens\":54,"
                       "\"prompt_tokens_details\":{\"cached_tokens\":48},"
                       "\"completion_tokens_details\":{\"reasoning_tokens\":2}}}\n\ndata: [DONE]") != NULL);

    // another conversation: read from the start, and its own state kept
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"bye\"}]}", plain, 2);
    CHECK(restores == 0 && prompt_len_seen == 28 && api_snap_n == 22);

    // the chat used the model meanwhile (main.c sets api_snap_n to 0): read from the start
    api_snap_n = 0;
    run_job(longer, plain, 2);
    CHECK(restores == 0 && prompt_len_seen == 54);
    CHECK(cached_tokens_are(0));

    // tool results after the kept question: read from the question's state, which stays the one kept; the tip's copy
    // is kept at this request's turn, where the next one of the run goes on, with room for two (the 9B's work memory).
    // With room for one and the files off (both models here, test_tool_chain has them on): no place for it, as before
    // 1.23.
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]," WEATHER_TOOL "}", plain, 2);
    int kept = api_snap_n;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},"
            "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\","
            "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},"
            "{\"role\":\"tool\",\"content\":\"18 C\"}]," WEATHER_TOOL "}", plain, 2);
    int more = room == 2;
    CHECK(kept > 0 && restores == 1 && restored_at == kept && saves == more && api_snap_n == kept);
    CHECK(more ? api_tip_n > kept : api_tip_n == 0);
    int tip = more ? api_tip_n : kept;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},"
            "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\","
            "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},"
            "{\"role\":\"tool\",\"content\":\"18 C\"},"
            "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_2\",\"type\":\"function\","
            "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},"
            "{\"role\":\"tool\",\"content\":\"9 C\"}]," WEATHER_TOOL "}", plain, 2);
    CHECK(restores == 1 && restored_at == tip && saves == more && api_snap_n == kept);
    CHECK(more ? api_tip_n > tip : !api_tip_n);

    snap_room(0);   // no room: nothing is kept
    api_snap_n = 0;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", plain, 2);
    CHECK(saves == 0 && api_snap_n == 0 && prompt_len_seen == 27);
}

#ifndef GARLIC_27B
// ---- the 9B: the second kept state, where the instructions end (the engine's pin) ---------------------------------
// The reply's text of the last answer
static void reply_text(char* out, size_t cap) {
    const char* m = strstr(wire, "\"content\":\"");
    const char* e = m ? strchr(m + 11, '"') : NULL;
    out[0] = 0;
    if (m && e && (size_t)(e - m - 11) < cap) snprintf(out, cap, "%.*s", (int)(e - m - 11), m + 11);
}

// A request whose system message is sys_len bytes of fill, with the messages after it and the rest of the body
static const char* pin_body(char* b, size_t cap, int sys_len, char fill, const char* messages, const char* rest) {
    size_t n = (size_t)snprintf(b, cap, "{\"messages\":[{\"role\":\"system\",\"content\":\"");
    memset(b + n, fill, (size_t)sys_len);
    n += (size_t)sys_len;
    snprintf(b + n, cap - n, "\"},%s],\"temperature\":0,\"max_tokens\":24%s}", messages, rest);
    return b;
}

static void pin_none(void) {   // nothing kept from the requests before
    api_snap_n = 0, api_pin_n = 0, eng.pin_n = 0;
}

static void test_pin(void) {
    static char b1[4096], b2[4096], b3[4096], bt[4096], r_pin[256], r_all[256], r_bad[256];
    const char* q1 = "{\"role\":\"user\",\"content\":\"the first task\"}";
    const char* q2 = "{\"role\":\"user\",\"content\":\"another task entirely\"}";
    const int S = 600 + 10;   // <im_start> "system\n" 600 bytes <im_end> "\n"
    snap_room(1);
    eng.pin_cap = 1 << 20;
    pin_none();
    model_on = 1;

    // the first request: the state after the instructions goes to the second place, the conversation's to the first
    run_job(pin_body(b1, sizeof(b1), 600, 's', q1, ""), NULL, 0);
    CHECK(strncmp(wire, "HTTP/1.1 200 OK", 15) == 0);
    CHECK(pin_saves == 1 && api_pin_n == S && eng.pin_n == S && pin_loads == 0);
    CHECK(saves == 1 && restores == 0 && api_snap_n > S);
    int whole1 = prompt_len_seen;

    // another conversation with the same instructions: the first copy does not match, the reading begins at the
    // instructions' end, and this conversation's state is kept in its turn
    run_job(pin_body(b2, sizeof(b2), 600, 's', q2, ""), NULL, 0);
    reply_text(r_pin, sizeof(r_pin));
    int read_pin = prompt_len_seen, snap2 = api_snap_n;
    CHECK(pin_loads == 1 && restores == 0 && restored_at == S && pin_saves == 0 && eng.pin_n == S);
    CHECK(saves == 1 && snap2 > S);
    CHECK(cached_tokens_are(S));
    // the same request with nothing kept: the whole prompt read, the same reply
    pin_none();
    run_job(b2, NULL, 0);
    reply_text(r_all, sizeof(r_all));
    CHECK(pin_loads == 0 && restores == 0 && prompt_len_seen == read_pin + S);
    CHECK(r_all[0] && !strcmp(r_pin, r_all));
    CHECK(pin_saves == 1 && api_pin_n == S && api_snap_n == snap2);

    // that conversation goes on: its own copy is the one used, and the instructions' state stays
    snprintf(b3, sizeof(b3), "%s,{\"role\":\"assistant\",\"content\":\"done\"},"
             "{\"role\":\"user\",\"content\":\"and now?\"}", q2);
    run_job(pin_body(bt, sizeof(bt), 600, 's', b3, ""), NULL, 0);
    CHECK(restores == 1 && restored_at == snap2 && pin_loads == 0 && pin_saves == 0 && eng.pin_n == S);

    // back to the first conversation: from the instructions' end again
    run_job(b1, NULL, 0);
    CHECK(pin_loads == 1 && restored_at == S && prompt_len_seen == whole1 - S && pin_saves == 0);

    // (the test notices a second state that is not the one after the instructions: another reply)
    api_snap_n = 0;
    m_pin ^= 0x1234u;
    run_job(b2, NULL, 0);
    reply_text(r_bad, sizeof(r_bad));
    CHECK(pin_loads == 1 && strcmp(r_bad, r_all) != 0);
    m_pin ^= 0x1234u;

    // other instructions: read from the start (the engine drops the state: a write before it), and theirs kept
    run_job(pin_body(b3, sizeof(b3), 600, 't', q1, ""), NULL, 0);
    CHECK(pin_loads == 0 && restores == 0 && prompt_len_seen == whole1);
    CHECK(pin_saves == 1 && api_pin_n == S && eng.pin_n == S && api_pin_ids[10] == (uint32_t)'t' + 1);

    // the chat ran the model from the start meanwhile (main.c sets api_snap_n to 0; the engine drops its state)
    api_snap_n = 0;
    m_touch(&eng, 0, 1);
    run_job(b3, NULL, 0);
    CHECK(pin_loads == 0 && restores == 0 && prompt_len_seen == whole1 && pin_saves == 1 && api_pin_n == S);

    // dictation or the voice used the first copy's memory, not the model's cache: the instructions' state stands
    api_snap_n = 0;
    run_job(b3, NULL, 0);
    CHECK(pin_loads == 1 && restored_at == S && prompt_len_seen == whole1 - S);

    // instructions shorter than API_PIN_MIN: read from the start, and no second state for them
    run_job(pin_body(bt, sizeof(bt), API_PIN_MIN - 11, 'u', q1, ""), NULL, 0);
    CHECK(pin_loads == 0 && pin_saves == 0 && eng.pin_n == 0 && saves == 1);
    run_job(pin_body(bt, sizeof(bt), API_PIN_MIN - 10, 'u', q1, ""), NULL, 0);
    CHECK(pin_saves == 1 && api_pin_n == API_PIN_MIN);

    // with tools, the instructions are the message that holds them, with the request's system text
    const char* weather = "{\"role\":\"user\",\"content\":\"Weather?\"}";
    run_job(pin_body(bt, sizeof(bt), 600, 's', weather, "," WEATHER_TOOL), NULL, 0);
    int T = api_pin_n;
    CHECK(pin_saves == 1 && T > S && eng.pin_n == T && pin_loads == 0);
    run_job(pin_body(bt, sizeof(bt), 600, 's', q2, "," WEATHER_TOOL), NULL, 0);
    CHECK(pin_loads == 1 && restored_at == T && pin_saves == 0);
    // tool results at the prompt's end after the instructions' state: this conversation's state is kept too
    api_snap_n = 0;
    snprintf(b3, sizeof(b3), "%s,{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":"
             "\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},"
             "{\"role\":\"tool\",\"content\":\"18 C\"}", weather);
    run_job(pin_body(bt, sizeof(bt), 600, 's', b3, "," WEATHER_TOOL), NULL, 0);
    CHECK(pin_loads == 1 && restored_at == T && saves == 1 && api_snap_n > T);
    // the same system text without the tools is another message: read from the start
    run_job(pin_body(bt, sizeof(bt), 600, 's', q2, ""), NULL, 0);
    CHECK(pin_loads == 0 && restores == 0 && pin_saves == 1 && api_pin_n == S);

    // an engine error while the prompt is read: neither state is kept
    api_snap_n = 0;
    fail_engine_at = 2;
    run_job(b1, NULL, 0);
    fail_engine_at = -1;
    CHECK(strncmp(wire, "HTTP/1.1 500", 12) == 0 && api_pin_n == 0 && eng.pin_n == 0 && api_snap_n == 0);

    // the client leaves while the instructions are read: nothing is kept of a prompt half read
    run_job(pin_body(bt, sizeof(bt), 600, 'v', q1, ""), NULL, 0);   // (other instructions: from the start)
    CHECK(pin_saves == 1 && api_pin_n == S);
    pin_none();
    client_left = 1;
    run_job(b1, NULL, 0);
    client_left = 0;
    CHECK(pin_saves == 0 && api_pin_n == 0 && saves == 0);

    // no place for the second state (no second block of GPU memory): read and kept as ever
    eng.pin_cap = 0;
    pin_none();
    run_job(b1, NULL, 0);
    reply_text(r_pin, sizeof(r_pin));
    CHECK(pin_saves == 0 && pin_loads == 0 && api_pin_n == 0 && saves == 1 && prompt_len_seen == whole1);
    run_job(b2, NULL, 0);
    reply_text(r_bad, sizeof(r_bad));
    CHECK(pin_loads == 0 && restores == 0 && prompt_len_seen == read_pin + S && !strcmp(r_bad, r_all));

    model_on = 0;
    pin_none();
    snap_room(0);
}

// ---- the 9B: the conversation on the disk ---------------------------------------------------------------------------
static void conv_wipe(void) {   // no file, nothing in memory, the store not opened yet
    char path[512];
    for (int s = 0; s < CONV_SLOTS_MAX; s++) {
        snprintf(path, sizeof(path), "%s%d.pt", conv_prefix, s), remove(path);
        snprintf(path, sizeof(path), "%s%d.kv", conv_prefix, s), remove(path);
        snprintf(path, sizeof(path), "%s%d.pt.tmp", conv_prefix, s), remove(path);
    }
    snprintf(path, sizeof(path), "%s.use", conv_prefix), remove(path);
    api_conv_state = 0, api_conv_n = 0;
    pin_none();
}
// The app closes and opens again: nothing of the model's memory is left, the files are
static void conv_restart(void) {
    pin_none();
    api_conv_state = 0, api_conv_n = 0;
    m_state = 0x77777777u;
    memset(m_kv, 0xAB, sizeof(m_kv));
    memset(m_ws, 0xCD, sizeof(m_ws));
}
static void conv_job(const char* body, char* reply, size_t cap) {   // a request, then what main.c does after it
    conv_loads = 0;
    run_job(body, NULL, 0);
    reply_text(reply, cap);
    api_conv_keep();
}
static long conv_file(int slot, const char* ext) {
    char path[512];
    snprintf(path, sizeof(path), "%s%d.%s", conv_prefix, slot, ext);
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}

static void test_conv(void) {
    static char b1[4096], b1b[4096], b2[4096], b3[4096], hist[4096];
    static char r1[256], r1b[256], r2[256], r[256], want1b[256], want2[256];
    const char* q1 = "{\"role\":\"user\",\"content\":\"the first task\"}";
    const char* q2 = "{\"role\":\"user\",\"content\":\"another task entirely\"}";
    const int S = 600 + 10;   // (the instructions, as test_pin)
    eng.asr.ws_begin = (uint64_t)(uintptr_t)m_ws;
    snap_room(1);
    eng.pin_cap = 0;
    model_on = 1, conv_on = 1;
    api_conv_slots = 2, api_conv_quota = 64, api_conv_min = 64;
    conv_wipe();
    pin_body(b1, sizeof(b1), 600, 's', q1, "");
    snprintf(hist, sizeof(hist), "%s,{\"role\":\"assistant\",\"content\":\"done\"},"
             "{\"role\":\"user\",\"content\":\"and now?\"}", q1);
    pin_body(b1b, sizeof(b1b), 600, 's', hist, "");
    pin_body(b2, sizeof(b2), 600, 's', q2, "");

    // what each request answers with nothing kept anywhere (the whole prompt read)
    conv_on = 0;
    api_conv_state = 0;
    run_job(b1b, NULL, 0), reply_text(want1b, sizeof(want1b));
    pin_none();
    run_job(b2, NULL, 0), reply_text(want2, sizeof(want2));
    conv_on = 1;
    conv_wipe();

    // a first request: read whole, and its copy goes to the disk once it is answered
    conv_job(b1, r1, sizeof(r1));
    int whole1 = prompt_len_seen, kept1 = api_snap_n;
    CHECK(strncmp(wire, "HTTP/1.1 200 OK", 15) == 0 && r1[0]);
    CHECK(saves == 1 && restores == 0 && conv_loads == 0 && kept1 > S);
    CHECK(api_conv.slot[0].used && api_conv.slot[0].n == (uint32_t)kept1 && !api_conv.slot[1].used);
    CHECK(conv_file(0, "pt") == 256 + 4 * kept1 + 4096 && conv_file(0, "kv") == 64 + 4 * kept1 + 16);
    // the same request again: the copy in memory serves it, and nothing is written again
    long pt0 = conv_file(0, "pt");
    conv_job(b1, r, sizeof(r));
    CHECK(restores == 1 && restored_at == kept1 && conv_loads == 0 && !strcmp(r, r1) && conv_file(0, "pt") == pt0);

    // the app starts again: the same request goes on from the disk, with the same reply
    conv_restart();
    conv_job(b1, r, sizeof(r));
    CHECK(conv_loads == 1 && restores == 1 && restored_at == kept1 && prompt_len_seen == whole1 - kept1);
    CHECK(!strcmp(r, r1) && api_snap_n == kept1);
    CHECK(cached_tokens_are(kept1));

    // the conversation goes on: from the copy in memory; the cache file grows by the new positions only
    conv_job(b1b, r1b, sizeof(r1b));
    int kept1b = api_snap_n, whole1b = prompt_len_seen + kept1;
    CHECK(restores == 1 && restored_at == kept1 && conv_loads == 0 && kept1b > kept1 && !strcmp(r1b, want1b));
    CHECK(api_conv.slot[0].n == (uint32_t)kept1b && !api_conv.slot[1].used);
    CHECK(conv_file(0, "kv") == 64 + 4 * kept1b + 32);

    // another conversation takes the model: read whole (nothing of it anywhere), kept in the second slot
    conv_job(b2, r2, sizeof(r2));
    int kept2 = api_snap_n;
    CHECK(conv_loads == 0 && restores == 0 && !strcmp(r2, want2));
    CHECK(api_conv.slot[1].used && api_conv.slot[1].n == (uint32_t)kept2 && api_conv.slot[0].n == (uint32_t)kept1b);
    // back to the first one: its copy in memory is gone, the disk has it
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept1b && prompt_len_seen == whole1b - kept1b && !strcmp(r, want1b));
    // and to the second
    conv_job(b2, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept2 && !strcmp(r, want2));

    // the chat ran the model meanwhile (main.c: api_snap_n = 0; its tokens are in the cache's first positions)
    api_snap_n = 0;
    for (int i = 0; i < 200; i++) m_kv[i] = 9000u + (uint32_t)i;
    m_state = 0x1111u;
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept1b && !strcmp(r, want1b));

    // (the test notices a cache or a state that is not the conversation's: another reply)
    conv_restart();
    conv_loads = 0;
    run_job(b1b, NULL, 0);
    CHECK(conv_loads == 1);
    conv_restart();
    api_conv_slots = 0;   // (nothing read from the disk, and the memory is not the conversation's: the whole prompt)
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 0 && restores == 0 && prompt_len_seen == whole1b && !strcmp(r, want1b));
    api_conv_slots = 2;

    // with the second state (the instructions' end): the disk is used when it reaches further, the second state
    // when the disk has nothing of the conversation
    eng.pin_cap = 1 << 20;
    conv_restart();
    snprintf(hist, sizeof(hist), "{\"role\":\"user\",\"content\":\"a third task, new\"}");
    pin_body(b3, sizeof(b3), 600, 's', hist, "");
    api_conv_min = 100000;   // (this one is not kept: too short to be worth it)
    conv_job(b3, r, sizeof(r));
    CHECK(conv_loads == 0 && pin_saves == 1 && eng.pin_n == S && api_conv.slot[0].used);
    CHECK(api_conv.slot[0].n == (uint32_t)kept1b && api_conv.slot[1].n == (uint32_t)kept2);   // (nothing new there)
    api_conv_min = 64;
    conv_job(b1b, r, sizeof(r));   // on the disk up to its last question: further than the instructions' end
    CHECK(conv_loads == 1 && pin_loads == 0 && restored_at == kept1b && !strcmp(r, want1b));
    CHECK(eng.pin_n == 0);         // (the cache's first positions were written: the engine dropped the second state)
    api_snap_n = 0;                // (the chat ran)
    api_conv_min = 100000;
    conv_job(b3, r, sizeof(r));    // read whole: the second state is made again
    CHECK(conv_loads == 0 && pin_saves == 1 && eng.pin_n == S);
    snprintf(hist, sizeof(hist), "{\"role\":\"user\",\"content\":\"a fourth one\"}");
    pin_body(b3, sizeof(b3), 600, 's', hist, "");
    conv_job(b3, r, sizeof(r));    // same instructions, a conversation the disk does not have: the second state
    CHECK(conv_loads == 0 && pin_loads == 1 && restored_at == S);
    api_conv_min = 64;
    eng.pin_cap = 0;
    pin_none();

    // a byte of the cache file changed: the request is answered from the whole prompt, rightly, the file is
    // removed, and the conversation is kept anew
    conv_restart();
    {
        char path[512];
        snprintf(path, sizeof(path), "%s0.kv", conv_prefix);
        FILE* f = fopen(path, "r+b");
        CHECK(f != NULL);
        if (f) {
            fseek(f, 64 + 12 + 300, SEEK_SET);
            int ch = fgetc(f);
            fseek(f, 64 + 12 + 300, SEEK_SET);
            fputc(ch ^ 1, f);
            fclose(f);
        }
    }
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 1 && prompt_len_seen == whole1b && !strcmp(r, want1b));   // (tried, then read from the start)
    CHECK(cached_tokens_are(0));
    CHECK(api_conv.slot[0].used && api_conv.slot[0].n == (uint32_t)kept1b);       // (kept again after the reply)
    conv_restart();
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept1b && !strcmp(r, want1b));

    // the app starts again with other weights, or as another version: the files are removed, nothing of them is read
    for (int what = 0; what < 3; what++) {
        conv_restart();
        if (what == 0) m_model = 2;
        else if (what == 1) m_app = "1.22";
        else m_weights = 6;   // (the same index, size and time: weights trained again)
        conv_job(b1b, r, sizeof(r));
        CHECK(api_conv.removed >= 1 && conv_loads == 0 && restores == 0 && prompt_len_seen == whole1b);
        CHECK(!strcmp(r, want1b) && api_conv.slot[0].used + api_conv.slot[1].used == 1);   // (and kept for this one)
        conv_restart();
        conv_job(b1b, r, sizeof(r));
        CHECK(conv_loads == 1 && restored_at == kept1b && !strcmp(r, want1b));
        conv_job(b2, r, sizeof(r));   // (two conversations there again, for the next round)
    }
    m_model = 1, m_app = "1.21", m_weights = 5;

    // the weights file cannot be read to tell these weights from others: nothing kept, nothing read, nothing removed
    conv_restart();
    conv_job(b1b, r, sizeof(r));   // (kept anew for these weights: the files of the round before were of others)
    conv_job(b2, r, sizeof(r));
    CHECK(api_conv.slot[0].used && api_conv.slot[1].used);
    conv_restart();
    m_weights = 0;
    long w_pt0 = conv_file(0, "pt"), w_kv0 = conv_file(0, "kv");
    long w_pt1 = conv_file(1, "pt"), w_kv1 = conv_file(1, "kv");
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 0 && prompt_len_seen == whole1b && !strcmp(r, want1b));
    conv_job(b2, r, sizeof(r));
    CHECK(api_conv_state == -1 && conv_loads == 0 && !strcmp(r, want2));
    CHECK(w_pt0 == conv_file(0, "pt") && w_kv0 == conv_file(0, "kv") && w_pt1 == conv_file(1, "pt") &&
          w_kv1 == conv_file(1, "kv") && w_pt0 > 0 && w_pt1 > 0);
    m_weights = 5;
    conv_restart();
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept1b && !strcmp(r, want1b));   // (the files were still there)

    // a conversation whose copy is as long as the one before it, token for token, is another copy: kept too
    conv_wipe();
    snprintf(hist, sizeof(hist), "{\"role\":\"user\",\"content\":\"the other task\"}");   // (as long as q1)
    pin_body(b3, sizeof(b3), 600, 's', hist, "");
    conv_job(b1, r, sizeof(r));
    conv_job(b3, r, sizeof(r));
    CHECK(api_snap_n == kept1 && api_conv.slot[0].n == (uint32_t)kept1 && api_conv.slot[1].n == (uint32_t)kept1);
    conv_restart();
    conv_job(b3, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept1);
    // a conversation on the disk shorter than what is worth reading from it now: the prompt is read whole
    conv_restart();
    api_conv_min = kept1 + 1;
    conv_job(b1, r, sizeof(r));
    CHECK(conv_loads == 0 && restores == 0 && prompt_len_seen == whole1 && !strcmp(r, r1));
    api_conv_min = kept1;
    conv_restart();
    conv_job(b1, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept1 && !strcmp(r, r1));
    api_conv_min = 64;

    // no room for the state in memory (the dictation's work memory is not there): nothing kept, nothing read
    conv_restart();
    eng.asr.ws_begin = eng.asr.ws_end = 0;
    conv_job(b1, r, sizeof(r));
    CHECK(conv_loads == 0 && saves == 0 && prompt_len_seen == whole1 && !strcmp(r, r1));

    conv_wipe();
    conv_on = 0, api_conv_state = 0, api_conv_min = 1024;
    model_on = 0;
    snap_room(0);
}

// The 9B's prompts at 64K: as long as the context the engine came up with
#if API_IDS >= 65536
static void test_64k(void) {
    static const uint32_t sc[] = {'O' + 1, 'K' + 1};
    eng.ctx_limit = 65536;
    run_job(long_body(60000, 0, 2), sc, 2);
    CHECK(strncmp(wire, "HTTP/1.1 200 OK", 15) == 0);
    CHECK(prompt_len_seen == 60000 + 8 + 17);   // (the user's message and the assistant's turn, see test_long_prompt)
    CHECK(strstr(wire, "\"content\":\"OK\"") != NULL);
    run_job(long_body(API_IDS - API_TAIL - 10, 0, 2), sc, 2);   // the longest messages: they end API_TAIL before 64K
    CHECK(strncmp(wire, "HTTP/1.1 200 OK", 15) == 0 && prompt_len_seen == API_IDS - API_TAIL - 2 + 17);
    run_job(long_body(API_IDS - API_TAIL - 9, 0, 2), sc, 2);    // one token more
    CHECK(strstr(wire, "context_length_exceeded") != NULL && engine_calls == 0);
    // without the second block the context is 32K: the same request is refused, with its count
    eng.ctx_limit = 32768;
    run_job(long_body(60000, 0, 2), sc, 2);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0 && engine_calls == 0);
    CHECK(strstr(error_message(), "maximum context length is 32768 tokens") != NULL);
    CHECK(strstr(error_message(), "60027 tokens (60025 in the messages, 2 in the completion)") != NULL);
    // a kept state past 32K: the next request of the conversation reads only its end
    eng.ctx_limit = 65536;
    snap_room(1);
    api_snap_n = 0;
    run_job(long_body(50000, 0, 2), sc, 2);
    CHECK(saves == 1 && api_snap_n == 50000 + 8 + 11);
    run_job(long_body(50000, 0, 3), sc, 2);   // (the same messages)
    CHECK(restores == 1 && restored_at == 50019 && prompt_len_seen == 6);
    snap_room(0);
    api_snap_n = 0;
    eng.ctx_limit = 4096;
}
#endif
#endif

// ---- a request read from the kept state and read whole: the same answer -------------------------------------------
// What a run leaves that the next one reads: the model, the kept states, the API's ids and the seed, the copies in
// files and what they cost. The 27B: its park. The 9B: the first copy (m_snap, and the work memory's words when the
// test gives it real memory), the second state (the instructions' end) and the conversation on the disk's bookkeeping.
typedef struct {
#ifdef GARLIC_27B
    uint32_t state, kv[32768], ring[M_RING][2], park_state, park_ring[M_RING][2], snap_ids[API_IDS];
    int park_n;
    uint32_t park_floor;
#else
    uint32_t state, kv[65536], snap, tip, ws[2048], pin, snap_ids[API_IDS], pin_ids[API_IDS];
    int pin_n, eng_pin_n, conv_n;
#endif
    int snap_n, tip_n, park_out_n[2], q_where, t_where, park_disk;
    ApiCost save_c, load_c;
    double tok_s;
    uint64_t park_key[2];
    uint8_t* park_file[2];   // (the files' bytes; NULL: none)
    long park_file_n[2];
    unsigned seed;
} World;
static World w_before;
static void world_save(World* w) {
#ifdef GARLIC_27B
    w->state = m_state, w->park_state = m_park.state;
    memcpy(w->kv, m_kv, sizeof(m_kv));
    memcpy(w->ring, m_ring, sizeof(m_ring));
    memcpy(w->park_ring, m_park.ring, sizeof(m_ring));
    memcpy(w->snap_ids, api_snap_ids, sizeof(api_snap_ids));
    w->park_n = eng.park_n, w->park_floor = eng.park_floor;
#else
    w->state = m_state, w->snap = m_snap, w->tip = m_tip, w->pin = m_pin;
    memcpy(w->kv, m_kv, sizeof(m_kv));
    memcpy(w->ws, m_ws, sizeof(m_ws));
    memcpy(w->snap_ids, api_snap_ids, sizeof(api_snap_ids));
    memcpy(w->pin_ids, api_pin_ids, sizeof(api_pin_ids));
    w->pin_n = api_pin_n, w->eng_pin_n = eng.pin_n, w->conv_n = api_conv_n;
#endif
    w->snap_n = api_snap_n, w->seed = seed;
    w->tip_n = api_tip_n, w->q_where = api_q_where, w->t_where = api_t_where, w->park_disk = api_park_disk;
    w->save_c = api_park_save, w->load_c = api_park_load, w->tok_s = api_tok_s;
    for (int s = 0; s < 2; s++) {
        w->park_out_n[s] = eng.park_out_n[s], w->park_key[s] = api_park_key[s];
        free(w->park_file[s]);
        w->park_file[s] = NULL, w->park_file_n[s] = -1;
        char path[512];
        api_park_path(s, path, sizeof(path));
        FILE* f = fopen(path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            w->park_file_n[s] = ftell(f);
            fseek(f, 0, SEEK_SET);
            w->park_file[s] = malloc((size_t)w->park_file_n[s] + 1);
            if (fread(w->park_file[s], 1, (size_t)w->park_file_n[s], f) != (size_t)w->park_file_n[s])
                w->park_file_n[s] = -2;
            fclose(f);
        }
    }
}
static void world_load(const World* w) {
#ifdef GARLIC_27B
    m_state = w->state, m_park.state = w->park_state;
    memcpy(m_kv, w->kv, sizeof(m_kv));
    memcpy(m_ring, w->ring, sizeof(m_ring));
    memcpy(m_park.ring, w->park_ring, sizeof(m_ring));
    memcpy(api_snap_ids, w->snap_ids, sizeof(api_snap_ids));
    eng.park_n = w->park_n, eng.park_floor = w->park_floor;
#else
    m_state = w->state, m_snap = w->snap, m_tip = w->tip, m_pin = w->pin;
    memcpy(m_kv, w->kv, sizeof(m_kv));
    memcpy(m_ws, w->ws, sizeof(m_ws));
    memcpy(api_snap_ids, w->snap_ids, sizeof(api_snap_ids));
    memcpy(api_pin_ids, w->pin_ids, sizeof(api_pin_ids));
    api_pin_n = w->pin_n, eng.pin_n = w->eng_pin_n, api_conv_n = w->conv_n;
#endif
    api_snap_n = w->snap_n, seed = w->seed;
    api_tip_n = w->tip_n, api_q_where = w->q_where, api_t_where = w->t_where, api_park_disk = w->park_disk;
    api_park_save = w->save_c, api_park_load = w->load_c, api_tok_s = w->tok_s;
    for (int s = 0; s < 2; s++) {
        eng.park_out_n[s] = w->park_out_n[s], api_park_key[s] = w->park_key[s];
        char path[512];
        api_park_path(s, path, sizeof(path));
        remove(path);
        if (w->park_file_n[s] >= 0) {
            FILE* f = fopen(path, "wb");
            fwrite(w->park_file[s], 1, (size_t)w->park_file_n[s], f);
            fclose(f);
        }
    }
}

// The response body without the per-run ids, time and cached prefix length.
static void answer_of(const char* w, char* out, size_t cap) {
    const char* body = strstr(w, "\r\n\r\n");
    const char cached_field[] = "\"cached_tokens\":";
    size_t n = 0;
    for (const char* p = body ? body + 4 : w; *p && n + 1 < cap;) {
        if (!strncmp(p, "chatcmpl-", 9)) {
            while (*p && *p != '"') p++;
        } else if (!strncmp(p, "\"created\":", 10)) {
            p += 10;
            while (*p >= '0' && *p <= '9') p++;
        } else if (!strncmp(p, cached_field, sizeof(cached_field) - 1)) {
            p += sizeof(cached_field) - 1;
            while (*p >= '0' && *p <= '9') p++;
        } else {
            out[n++] = *p++;
        }
    }
    out[n] = 0;
}

static char ans_whole[1 << 16], ans_kept[1 << 16];
static int whole_len, kept_read;   // the prompt's tokens read without the copy, and with it

// What the same requests would read with one copy (the oracle, when oracle_on): 0, as in 1.22, where the question's
// copy is kept at a turn that is not a tool call's or whose prompt began with no copy; 1, as this branch had it before,
// at every turn. Only where the copy is the only thing kept (no second state, no conversation on the disk: the 27B's
// park, or the 9B's dictation memory with room).
static int oracle_on, oracle_read[2], oracle_over;
static struct {
    int n;
    uint32_t ids[API_IDS];
} oracle_ref[2];
static void oracle_forget(void) { oracle_ref[0].n = oracle_ref[1].n = 0; }
static int body_tool_turn(const char* body) {   // (the last message is a tool's result)
    const char *r = NULL, *p = body;
    while ((p = strstr(p, "\"role\":\"")) != NULL) r = p, p += 8;
    return r && !strncmp(r + 8, "tool\"", 5);
}
static void oracle_step(const char* body, int head) {   // (head: where the request's turn begins, 0: unknown)
    int n = whole_len, tool = body_tool_turn(body), bound = head ? head : n - 1;
    for (int k = 0; k < 2; k++) {
        int match = oracle_ref[k].n > 0 && oracle_ref[k].n <= bound &&
                    !memcmp(oracle_ref[k].ids, api_ids, (size_t)oracle_ref[k].n * sizeof(uint32_t));
        int from = match ? oracle_ref[k].n : 0;
        oracle_read[k] = n - from;
        if (!match) oracle_ref[k].n = 0;
#ifdef GARLIC_27B
        int room = head <= (int)eng.park_reach;
#else
        int room = 1;
#endif
        if (head > from && head < n && room && (k == 1 || !tool || !match)) {
            oracle_ref[k].n = head;
            memcpy(oracle_ref[k].ids, api_ids, (size_t)head * sizeof(uint32_t));
        }
#ifdef GARLIC_27B
        if (next_pos > (int)eng.park_reach) oracle_ref[k].n = 0;   // (the reply wrote past the park's floor)
#endif
    }
    if (kept_read > oracle_read[0]) {
        oracle_over++;
        printf("read %d tokens where one copy as in 1.22 reads %d\n", kept_read, oracle_read[0]);
    }
}

// The request run from the kept state and reading its whole prompt, from the same point: 1 if the answers are the
// same (and a whole 200 reply). After it, the world is the kept run's. *at: where the kept run read from (-1: 0).
static int kept_vs_whole(const char* body, int* at) {
    world_save(&w_before);
    api_snap_n = 0;   // (main.c's way to have the prompt read whole)
#ifndef GARLIC_27B
    int conv_state = api_conv_state;
    api_pin_n = 0, api_conv_state = -1;   // (nor from the instructions' state or the disk: from position 0)
#endif
    run_job(body, NULL, 0);
    int whole_ok = !strncmp(wire, "HTTP/1.1 200 OK", 15) && cached_tokens_are(0);
    answer_of(wire, ans_whole, sizeof(ans_whole));
    whole_len = prompt_len_seen;
    int head = api_snap_n;   // (read from nothing, the question's copy is kept at the turn, where there is room)
    world_load(&w_before);
#ifndef GARLIC_27B
    api_conv_state = conv_state;
#endif
    run_job(body, NULL, 0);
    answer_of(wire, ans_kept, sizeof(ans_kept));
    kept_read = prompt_len_seen;
#ifdef GARLIC_27B
    int from_kept = restores;
#else
    int from_kept = restores || pin_loads;
#endif
    *at = from_kept ? restored_at : -1;
    if (oracle_on) oracle_step(body, head);
    return whole_ok && !strncmp(wire, "HTTP/1.1 200 OK", 15) && cached_tokens_are(from_kept ? restored_at : 0) &&
           !strcmp(ans_whole, ans_kept);
}

static void park_files_rm(void) {
    char path[512];
    for (int slot = 0; slot < 2; slot++) api_park_path(slot, path, sizeof(path)), remove(path);
}

static int near(double a, double b) { return (a - b) * (a - b) < 1e-12; }   // (times on the test's clock)

// What writing a file and reading it back cost: one measure of each (s), or none (-1: the first estimates)
static void park_costs(double s) {
    memset(&api_park_save, 0, sizeof(api_park_save)), memset(&api_park_load, 0, sizeof(api_park_load));
    if (s >= 0) api_cost_add(&api_park_save, s), api_cost_add(&api_park_load, s);
}

// The files on (disk), with what they cost measured as nothing: each is worth it from its least size on
static void park_files(int disk) {
    api_park_disk = disk, eng.park_out_n[0] = eng.park_out_n[1] = 0, api_tip_n = 0;
    park_secs = tok_secs = park_out_slow = 0, park_free = PARK_FREE_PLENTY;
    park_costs(0);
    api_tok_s = API_TOK_FIRST;
    park_files_rm();
}

#ifdef GARLIC_27B
// main.c's chat between two requests: a conversation from position 0. start_turn sets api_snap_n to 0 first; with
// zero 0 it does not, and only the engine can tell that the park is gone.
static void chat_turn(int zero) {
    oracle_forget();
    if (zero) api_snap_n = 0;
    engine_reset(&eng);
    m_touch(&eng, 0, 40);
    for (int i = 0; i < 40; i++) m_feed('c' + 1 + i % 3, i);
}

#define T27_SYS "{\"role\":\"system\",\"content\":\"You are a careful assistant. Answer briefly.\"}"
#define T27_Q1 "{\"role\":\"user\",\"content\":\"What is a delta rule?\"}"
#define T27_A1 "{\"role\":\"assistant\",\"content\":\"An update of a state by an error.\"}"
#define T27_Q2 "{\"role\":\"user\",\"content\":\"And a ring of keys?\"}"
#define T27_A2 "{\"role\":\"assistant\",\"content\":\"The last positions only, written in turn.\"}"
#define T27_Q3 "{\"role\":\"user\",\"content\":\"Thanks.\"}"

static void t27_begin(void) {
    model_on = 1, park_rings_off = 0;
    snap_room(1);
    engine_reset(&eng);
    api_snap_n = 0, eng.park_n = 0;
}

// The same request again; then the conversation one turn longer, twice: each read from where the last one's question
// was kept, with the same answer as reading it whole.
static void test27_repeat_extend(const char* extra) {
    t27_begin();
    static char b[4096];
    int at;
    snprintf(b, sizeof(b), "{\"messages\":[" T27_SYS "," T27_Q1 "],\"max_tokens\":30%s}", extra);
    CHECK(kept_vs_whole(b, &at) && at == -1 && saves == 1);
    int head1 = api_snap_n, n1 = whole_len;
    CHECK(head1 > 0 && eng.park_n == head1);
    CHECK(kept_vs_whole(b, &at) && at == head1 && kept_read == n1 - head1 && saves == 0);   // only the turn's start
    snprintf(b, sizeof(b), "{\"messages\":[" T27_SYS "," T27_Q1 "," T27_A1 "," T27_Q2 "],\"max_tokens\":30%s}", extra);
    CHECK(kept_vs_whole(b, &at) && at == head1 && kept_read == whole_len - head1 && saves == 1);
    int head2 = api_snap_n;
    CHECK(head2 > head1 && eng.park_n == head2);
    snprintf(b, sizeof(b), "{\"messages\":[" T27_SYS "," T27_Q1 "," T27_A1 "," T27_Q2 "," T27_A2 "," T27_Q3
             "],\"max_tokens\":30%s}", extra);
    CHECK(kept_vs_whole(b, &at) && at == head2 && api_snap_n > head2);
    // another conversation: read from the start, its own state kept
    snprintf(b, sizeof(b), "{\"messages\":[" T27_Q2 "],\"max_tokens\":30%s}", extra);
    CHECK(kept_vs_whole(b, &at) && at == -1 && kept_read == whole_len && saves == 1 && api_snap_n > 0);
}

// An agent's run of tool calls: every request after the question goes on from the state the one before it kept at
// its own turn (the tip's copy, in the park), while the question's copy waits in a file (written once, at the run's
// first step). A new question after the run leaves it at the question's turn (the template drops the run's
// reasoning): read from the question's copy. Without the files (disk 0) the park keeps the question's copy only, as
// before 1.23: every step reads from it. Never more than one copy would read.
static void test27_tools(void) {
    static const char* q = "{\"role\":\"user\",\"content\":\"Weather in Lima?\"}";
    static const char* call1 = "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":"
                               "\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":"
                               "\\\"Lima\\\"}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"18 C\"}";
    static const char* call2 = "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_2\",\"type\":"
                               "\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":"
                               "\\\"Cusco\\\"}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"call_2\",\"content\":\"9 C\"}";
    static char b[8192];
    for (int disk = 1; disk >= 0; disk--) {
        t27_begin();
        park_files(disk);
        oracle_on = 1, oracle_over = 0;
        oracle_forget();
        int at, ds = disk_saves_all(), dl = disk_loads_all();
        snprintf(b, sizeof(b), "{\"messages\":[%s]," WEATHER_TOOL ",\"max_tokens\":30}", q);
        CHECK(kept_vs_whole(b, &at) && at == -1 && saves == 1);
        int head_q = api_snap_n;
        CHECK(head_q >= API_PARK_STEP && eng.park_n == head_q && api_q_where == API_IN_PARK);
        snprintf(b, sizeof(b), "{\"messages\":[%s,%s]," WEATHER_TOOL ",\"max_tokens\":30}", q, call1);
        CHECK(kept_vs_whole(b, &at) && at == head_q && api_snap_n == head_q);
        int head_1 = api_tip_n;
        if (disk)   // (the question's copy to its file, the tip's to the park)
            CHECK(saves == 2 && head_1 > head_q && eng.park_n == head_1 && api_q_where == API_IN_FILE &&
                  api_t_where == API_IN_PARK && eng.park_out_n[0] == head_q);
        else
            CHECK(saves == 0 && head_1 == 0 && eng.park_n == head_q);
        snprintf(b, sizeof(b), "{\"messages\":[%s,%s,%s]," WEATHER_TOOL ",\"max_tokens\":30}", q, call1, call2);
        CHECK(kept_vs_whole(b, &at) && at == (disk ? head_1 : head_q) && api_snap_n == head_q);
        CHECK(disk ? saves == 1 && api_tip_n > head_1 && eng.park_n == api_tip_n : saves == 0 && api_tip_n == 0);
        // (the park, not the file, below its floor: the run's one file is the question's copy, never read in the run)
        CHECK(disk_saves_all() == ds + disk && disk_loads_all() == dl);
        snprintf(b, sizeof(b), "{\"messages\":[%s,%s,%s,{\"role\":\"assistant\",\"content\":\"18 C and 9 C.\"},"
                 "{\"role\":\"user\",\"content\":\"And Arequipa?\"}]," WEATHER_TOOL ",\"max_tokens\":30}", q, call1,
                 call2);
        dl = disk_loads[0];
        CHECK(kept_vs_whole(b, &at) && at == head_q && kept_read == whole_len - head_q && saves == 1 &&
              api_snap_n > head_q && api_tip_n == 0 && api_q_where == API_IN_PARK);
        CHECK(disk_loads[0] == dl + disk && oracle_over == 0);
    }
    oracle_on = 0;
    park_files(0);
}

// The park's floor: a reply that writes past it drops the copy (the next request reads its prompt whole); a prompt
// that passes it keeps nothing. The answers are the same as reading whole, only slower.
static void test27_floor(void) {
    t27_begin();
    static char b[8192];
    int at;
    snprintf(b, sizeof(b), "{\"messages\":[" T27_SYS "," T27_Q1 "],\"max_tokens\":30}");
    CHECK(kept_vs_whole(b, &at) && saves == 1);
    int head1 = api_snap_n;
    t27_begin();
    eng.park_reach = (uint32_t)head1 + 8;   // the floor just past the prompt's beginning: the reply reaches it
    CHECK(kept_vs_whole(b, &at) && at == -1 && saves == 1 && api_snap_n == 0 && eng.park_n == 0);
    snprintf(b, sizeof(b), "{\"messages\":[" T27_SYS "," T27_Q1 "," T27_A1 "," T27_Q2 "],\"max_tokens\":30}");
    CHECK(kept_vs_whole(b, &at) && at == -1 && kept_read == whole_len);   // read whole: the copy was overwritten
    CHECK(saves == 0 && api_snap_n == 0);   // (and this prompt's beginning is past the floor: nothing kept)
    // a long prompt past the floor, its next turn: read whole, the same answers
    eng.park_reach = 200;
    static char longq[1200];
    memset(longq, 'x', 700);
    longq[700] = 0;
    snprintf(b, sizeof(b), "{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],\"max_tokens\":20}", longq);
    CHECK(kept_vs_whole(b, &at) && at == -1 && saves == 0 && api_snap_n == 0);
    snprintf(b, sizeof(b), "{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}," T27_A1 "," T27_Q2
             "],\"max_tokens\":20}", longq);
    CHECK(kept_vs_whole(b, &at) && at == -1 && saves == 0);
    // the floor exactly at the prompt's beginning: kept, then dropped by the turn's own start
    snprintf(b, sizeof(b), "{\"messages\":[" T27_Q1 "],\"max_tokens\":20}");
    eng.park_reach = 3072;
    CHECK(kept_vs_whole(b, &at) && saves == 1);
    int head = api_snap_n;
    t27_begin();
    eng.park_reach = (uint32_t)head;
    CHECK(kept_vs_whole(b, &at) && at == -1 && saves == 1 && eng.park_n == 0 && api_snap_n == 0);
    snap_room(1);
}

// The chat between two requests: the copy is not used (main.c says so, or the engine has dropped it), the answers
// stay the same; the system prompt's state saved meanwhile takes the park's place.
static void test27_chat(void) {
    static char b1[4096], b2[4096];
    int at;
    snprintf(b1, sizeof(b1), "{\"messages\":[" T27_SYS "," T27_Q1 "],\"max_tokens\":30}");
    snprintf(b2, sizeof(b2), "{\"messages\":[" T27_SYS "," T27_Q1 "," T27_A1 "," T27_Q2 "],\"max_tokens\":30}");
    for (int how = 0; how < 5; how++) {
        t27_begin();
        CHECK(kept_vs_whole(b1, &at) && saves == 1 && api_snap_n > 0);
        if (how == 0) chat_turn(1);                  // a chat turn (start_turn sets api_snap_n to 0)
        if (how == 1) chat_turn(0);                  // one that writes from 0 without saying so
        if (how == 2) eng.park_n = 0, m_park.state ^= 1;   // the system prompt's state saved (engine_snap_save)
        if (how == 3) {                              // "Pensar": the chat's reasoning parks its own state
            chat_turn(1);
            CHECK(engine_park_save(&eng, 30) == 0);
        }
        if (how == 4) {   // both without a word to the API: the park is another one now, for another place
            chat_turn(0);
            CHECK(engine_park_save(&eng, 30) == 0 && api_snap_n > 30);
        }
        CHECK(kept_vs_whole(b2, &at) && at == -1 && kept_read == whole_len && saves == 1);
        CHECK(kept_vs_whole(b2, &at) && at > 0);   // (and kept again)
        chat_turn(1);
        CHECK(kept_vs_whole(b1, &at) && at == -1);   // back to the API after the chat
    }
}

// A park without the rings (the 9B's copy) would not do: the window's keys that the reply overwrote are wrong after
// it. The mock model sees it, so the checks above would.
static void test27_rings_needed(int disk) {   // (disk: the copy in the file)
    t27_begin();
    static char b[4096], sys[1400];
    memset(sys, 's', 1200);   // (a file of a question's copy alone: API_PARK_ALONE tokens at least)
    sys[1200] = 0;
    if (disk) eng.park_reach = 0, park_files(1);
    int at, differ = 0;
    for (int i = 0; i < 6; i++) {
        snprintf(b, sizeof(b), "{\"messages\":[{\"role\":\"system\",\"content\":\"%s\"},{\"role\":\"user\","
                 "\"content\":\"Question %d?\"}],\"max_tokens\":40}", disk ? sys : "Answer briefly.", i);
        api_snap_n = 0;
        park_rings_off = 0;
        kept_vs_whole(b, &at);
        park_rings_off = 1;
        differ += !kept_vs_whole(b, &at) && at > 0;
    }
    park_rings_off = 0;
    CHECK(differ > 0);
    if (disk) {
        CHECK(disk_loads[0] > 0);
        park_files(0);
        api_snap_n = 0;
        snap_room(1);
    }
}

static const char* chain_body(int steps, const char* tail, const char* extra);

// The copies in files (no place for a park: 16K, 8K). A question's copy alone is written from API_PARK_ALONE tokens
// on, a tip's from API_PARK_STEP; each step goes on from the tip's. A file changed, missing, of another save, or one
// that something wrote before since, is not used: the prompt is read from the other copy, or whole, with the same
// answer. A file that cannot be written, or one past the room the disk says it has, keeps nothing (a disk that does
// not say, as the console's: written all the same). A file is
// not written where reading the tokens it spares is quicker than writing and reading it back. The rings are needed
// there too.
static void test27_disk(void) {
    int at, h, hq;
    static char saved_path[400];
    t27_begin();
    eng.park_reach = 0, eng.ctx_limit = 32768;
    park_files(1);
    // a question shorter than API_PARK_ALONE: nothing kept
    static char b[4096];
    snprintf(b, sizeof(b), "{\"messages\":[" T27_SYS "," T27_Q1 "],\"max_tokens\":30}");
    CHECK(kept_vs_whole(b, &at) && at == -1 && saves == 0 && api_snap_n == 0);
    // the run's question (longer): kept in file q; its first step from it, kept at its turn in file t
    int ds = disk_saves[0];
    CHECK(kept_vs_whole(chain_body(0, NULL, NULL), &at) && at == -1 && saves == 1 && api_snap_n >= API_PARK_ALONE);
    CHECK(disk_saves[0] == ds + 2 && api_q_where == API_IN_FILE && eng.park_out_n[0] == api_snap_n);
    hq = api_snap_n;
    int dl = disk_loads[0];
    CHECK(kept_vs_whole(chain_body(1, NULL, NULL), &at) && at == hq && disk_loads[0] == dl + 1 && saves == 1);
    CHECK(api_tip_n > hq && api_t_where == API_IN_FILE && eng.park_out_n[1] == api_tip_n);
    // a byte of the tip's file changed: in the state, the rings or past them (read, the checksum differs), in the
    // header (not read). The question's copy serves.
    static const long flips[] = {64 + 1, 64 + 4 + 100, 64 + 4 + 512 + 5000, 20};
    char tpath[512];
    api_park_path(1, tpath, sizeof(tpath));
    for (int i = 0; i < 4; i++) {
        h = api_tip_n;
        FILE* f = fopen(tpath, "r+b");
        fseek(f, flips[i], SEEK_SET);
        int ch = fgetc(f);
        fseek(f, flips[i], SEEK_SET);
        fputc(ch ^ 0x10, f);
        fclose(f);
        int tl = disk_loads[1];
        CHECK(kept_vs_whole(chain_body(3 + i, NULL, NULL), &at) && at == hq && kept_read == whole_len - hq);
        CHECK(disk_loads[1] == tl + (flips[i] >= 64));
        CHECK(kept_vs_whole(chain_body(3 + i, NULL, NULL), &at) && at > h && api_tip_n > h);   // (kept again)
    }
    // missing; another save's key; a write before both that nobody told the API of (then read whole)
    for (int i = 0; i < 3; i++) {
        h = api_tip_n;
        if (i == 0) remove(tpath);
        if (i == 1) api_park_key[1] ^= 1;
        if (i == 2) chat_turn(0);
        CHECK(kept_vs_whole(chain_body(7 + i, NULL, NULL), &at) && saves == 1);
        CHECK(i < 2 ? at == hq && kept_read == whole_len - hq : at <= 0 && kept_read == whole_len);
        if (i == 2) hq = api_snap_n;
        CHECK(kept_vs_whole(chain_body(7 + i, NULL, NULL), &at) && at > h);
    }
    // a file that cannot be written (nor read: the copies before are not found there either): nothing kept, the next
    // request read whole
    snprintf(saved_path, sizeof(saved_path), "%s", park_path);
    snprintf(park_path, sizeof(park_path), "%s", "no_such_folder/api_run27_park");
    CHECK(kept_vs_whole(chain_body(10, NULL, NULL), &at) && at <= 0 && saves == 0 && api_snap_n == 0);
    CHECK(kept_vs_whole(chain_body(11, NULL, NULL), &at) && at == -1 && kept_read == whole_len && api_snap_n == 0);
    snprintf(park_path, sizeof(park_path), "%s", saved_path);
    // a disk that does not say how much room it has (the console's): written all the same
    park_files_rm();
    park_free = -1;
    CHECK(kept_vs_whole(chain_body(11, NULL, NULL), &at) && at == -1 && saves == 1 && api_snap_n > 0);
    CHECK(api_q_where == API_IN_FILE && eng.park_out_n[0] == api_snap_n);
    // one that says it has less than it keeps free: nothing written (with no file there before)
    park_files_rm();
    api_snap_n = 0;
    park_free = ((long long)api_park_reserve << 20) - 1;
    CHECK(kept_vs_whole(chain_body(11, NULL, NULL), &at) && at == -1 && saves == 0 && api_snap_n == 0);
    park_free = PARK_FREE_PLENTY;
    CHECK(kept_vs_whole(chain_body(11, NULL, NULL), &at) && at == -1 && saves == 1 && api_snap_n > 0);
    hq = api_snap_n;
    tok_secs = 0.01;   // (reading a token takes 10 ms: measured as this step is read)
    CHECK(kept_vs_whole(chain_body(12, NULL, NULL), &at) && at == hq && saves == 1 && api_tip_n > hq);
    CHECK(near(api_tok_s, tok_secs));
    // a slow disk: 24 s to write or read a file, with nothing measured before (the first estimates, API_PARK_FIRST).
    // A tip that spares fewer tokens than reading the tip before and writing it take (here the 2 steps since the
    // question's copy, 17.4 s, against 24 + 1 s): not written, the next step reads from the tip before; a tip that
    // spares more (3 steps, 26.1 s) is written again.
    park_costs(-1);
    CHECK(api_cost(&api_park_save) == API_PARK_FIRST && api_cost(&api_park_load) == API_PARK_FIRST);
    park_secs = 24;
    h = api_tip_n;
    CHECK(kept_vs_whole(chain_body(13, NULL, NULL), &at) && at == h && saves == 0 && api_tip_n == h);
    CHECK(near(api_cost(&api_park_load), 24) && api_cost(&api_park_save) == API_PARK_FIRST);
    CHECK(kept_vs_whole(chain_body(14, NULL, NULL), &at) && at == h && saves == 1 && api_tip_n > h);
    CHECK(near(api_cost(&api_park_save), 24));
    // an earlier run's files: removed when the app starts (main.c)
    char qpath[512];
    api_park_path(0, qpath, sizeof(qpath));
    FILE* fq = fopen(qpath, "rb");
    FILE* ft = fopen(tpath, "rb");
    CHECK(fq && ft);
    if (fq) fclose(fq);
    if (ft) fclose(ft);
    api_park_clean();
    fq = fopen(qpath, "rb"), ft = fopen(tpath, "rb");
    CHECK(!fq && !ft);
    if (fq) fclose(fq);
    if (ft) fclose(ft);
    // switched off (main.c, /data/garlic_park27.txt "0"): nothing kept past the floor
    park_files(0);
    api_snap_n = 0;
    CHECK(kept_vs_whole(chain_body(13, NULL, NULL), &at) && at == -1 && saves == 0 && api_snap_n == 0);
    // the rings: a file without them would give other answers, and the test would see it
    eng.ctx_limit = 4096;
    test27_rings_needed(1);
    park_files_rm();
    snap_room(1);
}
#endif

// ---- an agent's long run of tool calls ----------------------------------------------------------------------------
// A question, then CHAIN_STEPS requests that each add the model's call (CHAIN_R tokens in the prompt, from its turn's
// <|im_start|> on: the empty thought block, the call, <|im_end|> "\n") and the tool's result (CHAIN_T tokens: the
// user turn that holds it). Every request is read from the kept state and whole (kept_vs_whole): the same answer, and
// it reads only the last step and the next turn's opening (CHAIN_H: <|im_start|> "assistant\n" and the empty thought
// block, 17 tokens with the mock's one token per byte), whatever the step. Then a new question, which leaves the run
// at the question's turn. how: 0 nothing else kept; 1 the 9B's second state; 2 the 9B's conversation on the disk;
// 3 a seed at temperature 0.8 (the 27B: one seed for the whole prompt); 4 reasoning on; 5 the 27B with the park's
// floor after the third step (the copies past it in the file); 6 the 27B with no place for a park (16K, 8K: every copy
// in the file). Besides 0 (the run that is measured), another use of the model between two steps and a client that
// leaves while a prompt is read.
#define CHAIN_STEPS 15
#define CHAIN_T 650
#define CHAIN_R 220
#define CHAIN_H 17
#define CHAIN_SYS "{\"role\":\"system\",\"content\":\"You are a coding agent. Use the tools.\"}"
#define CHAIN_Q "{\"role\":\"user\",\"content\":\"Find the weather in every city of the list.\"}"
static char chain_b[65536];
static int chain_steps_read[CHAIN_STEPS + 1], chain_prompt[CHAIN_STEPS + 1];   // (the last run's, for the log)

// The request after `steps` steps (and with `tail`, more messages after them); `extra` ends the body.
static const char* chain_body(int steps, const char* tail, const char* extra) {
    size_t n = (size_t)snprintf(chain_b, sizeof(chain_b), "{\"messages\":[" CHAIN_SYS "," CHAIN_Q);
    for (int s = 1; s <= steps; s++) {
        // the call: <tool_call> "\n<function=get_weather>\n" "<parameter=city>\n" v "\n</parameter>\n" "</function>\n"
        // </tool_call> is 69 + v tokens; with the thought block (6) and <|im_end|> "\n" (2) the turn is CHAIN_R
        char city[CHAIN_R];
        int v = CHAIN_R - 8 - 69;
        snprintf(city, sizeof(city), "City %02d ", s);
        memset(city + 8, 'a' + s % 26, (size_t)(v - 8));
        city[v] = 0;
        n += (size_t)snprintf(chain_b + n, sizeof(chain_b) - n,
                              ",{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_%d\",\"type\":"
                              "\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":"
                              "\\\"%s\\\"}\"}}]}", s, city);
        // the result: <|im_start|> "user" "\n" <tool_response> "\n" text "\n" </tool_response> <|im_end|> "\n" is
        // 12 + text tokens
        char text[CHAIN_T];
        int t = CHAIN_T - 12;
        snprintf(text, sizeof(text), "Result %02d: ", s);
        memset(text + 11, 'A' + s % 26, (size_t)(t - 11));
        text[t] = 0;
        n += (size_t)snprintf(chain_b + n, sizeof(chain_b) - n,
                              ",{\"role\":\"tool\",\"tool_call_id\":\"call_%d\",\"content\":\"%s\"}", s, text);
    }
    snprintf(chain_b + n, sizeof(chain_b) - n, "%s]," WEATHER_TOOL ",\"max_tokens\":24%s}", tail ? tail : "",
             extra ? extra : ",\"temperature\":0");
    return chain_b;
}

// What another use of the model does between two requests (main.c sets api_snap_n to 0; the model's cache is written
// from position 0)
static void chain_other_use(void) {
    oracle_forget();
#ifdef GARLIC_27B
    chat_turn(1);
#else
    api_snap_n = 0;
    engine_reset(&eng);
    m_touch(&eng, 0, 40);
    for (int i = 0; i < 40; i++) m_feed('c' + 1 + i % 3, i);
#endif
}

static int kept_top(void) { return api_snap_n > 0 && api_tip_n > api_snap_n ? api_tip_n : api_snap_n; }

static void test_tool_chain(int how) {
    const char* extra = how == 3 ? ",\"temperature\":0.8,\"seed\":7" : how == 4 ? ",\"think\":true,\"temperature\":0"
                                                                                : NULL;
    int open_h = how == 4 ? CHAIN_H - 4 : CHAIN_H;   // (reasoning on: the turn opens with <think> "\n" only)
    int at, head_prev, ok = 1;
    eng.ctx_limit = 32768;
    model_on = 1;
    snap_room(1);
    engine_reset(&eng);
    api_snap_n = 0;
#ifdef GARLIC_27B
    eng.park_reach = how == 5 ? 3000 : how == 6 ? 0 : 16384, eng.park_n = 0;   // (the 32K cache's floor: 16384)
    oracle_on = 1;
#else
    eng.pin_cap = how == 1 ? 1 << 20 : 0;
    pin_none();
    conv_on = how == 2;
    api_conv_state = 0, api_conv_n = 0, api_conv_min = 64;
    if (how == 2) {
        eng.asr.ws_begin = (uint64_t)(uintptr_t)m_ws;
        conv_wipe();
    }
    snap_room(how == 5 ? 2 : 1);   // (room for one, as on the console: the tips' copies in a file; 5: room for two)
    oracle_on = how != 1 && how != 2;   // (the oracle knows of one copy only)
#endif
    park_files(1);
    int loads_past = 0, ds = disk_saves_all(), dl0 = disk_loads_all(), ts = tip_saves_all();
    (void)ts;
    oracle_over = 0;
    oracle_forget();
    // the question: read whole, its state kept (the 9B: and on the disk once it is answered; the 27B with no park: in
    // a file of its own)
    CHECK(kept_vs_whole(chain_body(0, NULL, extra), &at) && saves == 1);
    int head_q = api_snap_n;
    chain_prompt[0] = whole_len, chain_steps_read[0] = kept_read;
#ifndef GARLIC_27B
    if (how == 2) {
        api_conv_keep();
        CHECK(api_conv.slot[0].used && api_conv.slot[0].n == (uint32_t)head_q);
    }
    long kv_q = how == 2 ? conv_file(0, "kv") : 0;
#endif
    head_prev = head_q;
    for (int s = 1; s <= CHAIN_STEPS; s++) {
        int dl = disk_loads_all();
        int fine = kept_vs_whole(chain_body(s, NULL, extra), &at);
        chain_prompt[s] = whole_len, chain_steps_read[s] = kept_read;
        // each step goes on from the one before, reads that step and the next turn's opening, and keeps its own turn
        // (the tip's copy; the question's stays)
        int from = head_prev;
        int step_ok = fine && at == from && kept_top() > head_prev && saves >= 1 && saves <= 2 &&
                      kept_read == (from < 0 ? whole_len : CHAIN_T + CHAIN_R + open_h) && kept_read <= whole_len;
        if (!step_ok) printf("tool chain (%d), step %d: same %d, from %d (want %d), read %d of %d\n", how, s, fine, at,
                             from, kept_read, whole_len);
        ok &= step_ok;
        if (how == 0 && s < 8) ok &= api_snap_n == head_q && api_tip_n == kept_top();
#ifdef GARLIC_27B
        if (how == 0) ok &= saves == (s == 1 ? 2 : 1);   // (the first step: the question's copy to its file too)
        if (from > 0 && (how == 6 || head_prev > (int)eng.park_reach)) {   // (that copy was a file's)
            ok &= disk_loads_all() == dl + 1;
            loads_past++;
        }
#else
        ok &= saves == 1;
        if (from > api_snap_n && how != 5) ok &= disk_loads[1] == dl + 1, loads_past++;   // (a tip's copy: a file's)
        else ok &= disk_loads_all() == dl;
#endif
#ifndef GARLIC_27B
        if (how == 2) {   // (a copy at a call's turn stays in memory: the disk keeps the question's)
            api_conv_keep();
            ok &= api_conv.slot[0].n == (uint32_t)head_q && !api_conv.slot[1].used && conv_file(0, "kv") == kv_q;
        }
#endif
        head_prev = kept_top();
        // another use of the model between two steps: the next one is read whole (the 9B with the disk: from the
        // question's copy there), with the same answer
        if (s == 8 && how) {
            chain_other_use();
#ifndef GARLIC_27B
            conv_loads = 0;
#endif
            CHECK(kept_vs_whole(chain_body(s, NULL, extra), &at));
#ifndef GARLIC_27B
            if (how == 2) CHECK(conv_loads == 1 && at == head_q && kept_read == whole_len - head_q);
            else
#endif
                CHECK(at == -1 && kept_read == whole_len);
            head_prev = kept_top();
        }
        if (s == 11 && how) {   // the client leaves while the next step's prompt is read: the kept state stays good
            gone_at_call = 2;
            run_job(chain_body(s + 1, NULL, extra), NULL, 0);
            gone_at_call = -1;
            CHECK(wire_n == 0 && saves == 0 && kept_top() == head_prev);
        }
    }
    CHECK(ok);
#ifdef GARLIC_27B
    // below the park's floor the run's tips are the park's: one file written in the whole run (the question's copy,
    // at the first step), none read
    if (how == 0) CHECK(disk_saves_all() == ds + 1 && disk_loads_all() == dl0);
#else
    // with room for one, every tip's copy in a file: written at each step, read at each but the first (from the
    // question's copy in memory); with room for two, none
    if (how == 0) CHECK(disk_saves[1] == ds + CHAIN_STEPS && disk_loads[1] == dl0 + CHAIN_STEPS - 1);
    if (how == 0) CHECK(loads_past == CHAIN_STEPS - 1 && tip_saves_all() == ts);
    if (how == 5) CHECK(disk_saves_all() == ds && disk_loads_all() == dl0 && tip_saves_all() == ts + CHAIN_STEPS);
    CHECK(ws_outside == 0);
#endif
    // the run is answered, and a new question comes: the run's reasoning goes, so the prompt leaves the run at the
    // question's turn; it is read from the question's copy (after another use of the model between the steps: from
    // the question's copy on the disk, the instructions' state, or the start)
#ifndef GARLIC_27B
    conv_loads = 0;
#else
    int ql = disk_loads[0];
#endif
    CHECK(kept_vs_whole(chain_body(CHAIN_STEPS,
                                   ",{\"role\":\"assistant\",\"content\":\"All found.\"},"
                                   "{\"role\":\"user\",\"content\":\"And the coldest one?\"}", extra), &at));
    CHECK(saves == 1 && api_snap_n > head_q && api_tip_n == 0);
    if (how == 0) CHECK(at == head_q && kept_read == whole_len - head_q);
#ifdef GARLIC_27B
    if (how == 0) CHECK(disk_loads[0] == ql + 1);
    else CHECK(at == -1 && kept_read == whole_len);
    if (how == 5) CHECK(loads_past >= 8 && loads_past <= CHAIN_STEPS - 2);
    if (how == 6) CHECK(loads_past == CHAIN_STEPS);
#else
    if (how == 2) CHECK(conv_loads == 0 && at == head_q && kept_read == whole_len - head_q);   // (still in memory)
    else if (how == 1) CHECK(pin_loads == 1 && at > 0 && at < head_q);
    else if (how) CHECK(at == -1 && kept_read == whole_len);
    if (how == 2) conv_wipe();
    conv_on = 0, api_conv_state = 0, api_conv_min = 1024;
    eng.asr.ws_begin = 0;
    eng.pin_cap = 0;
    pin_none();
#endif
    park_files(0);
    CHECK(oracle_over == 0);
    oracle_on = 0;
    model_on = 0;
    snap_room(0);
    api_snap_n = api_tip_n = 0;
    eng.ctx_limit = 4096;
}

// Long instructions (REV_SYS tokens), a question and three steps of a run, each with a result of about REV_T tokens.
// Then a new question (sequence 0); or a fourth step with the second step's result changed (the same length), then
// the second step again (sequence 1). Each request reads no more than with one copy kept as in 1.22; the table
// (printed once) also has what one copy kept at every turn would read.
#define REV_SYS 2950
#define REV_T 330
static const char* rev_body(int steps, int edit, const char* tail) {
    static char sys[REV_SYS + 1];
    memset(sys, 'i', REV_SYS);
    sys[REV_SYS] = 0;
    size_t n = (size_t)snprintf(chain_b, sizeof(chain_b), "{\"messages\":[{\"role\":\"system\",\"content\":\"%s\"},"
                                "{\"role\":\"user\",\"content\":\"Check the forecast of three cities.\"}", sys);
    for (int s = 1; s <= steps; s++) {
        char text[REV_T];
        memset(text, edit && s == 2 ? 'z' : 'A' + s, REV_T - 13);
        text[REV_T - 13] = 0;
        n += (size_t)snprintf(chain_b + n, sizeof(chain_b) - n,
                              ",{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_%d\",\"type\":"
                              "\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":"
                              "\\\"City %d\\\"}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"call_%d\","
                              "\"content\":\"%s\"}",
                              s, s, s, text);
    }
    snprintf(chain_b + n, sizeof(chain_b) - n, "%s]," WEATHER_TOOL ",\"max_tokens\":24,\"temperature\":0}",
             tail ? tail : "");
    return chain_b;
}

static void test_reviewer_case(int log) {
    static const char* names[2][5] = {{"question", "step 1", "step 2", "step 3", "new question"},
                                      {"question", "step 1", "step 2", "step 3", "step 4, step 2 changed"}};
    int reads[2][6][3];
    for (int seq = 0; seq < 2; seq++) {
        int at, head_q = 0;
        eng.ctx_limit = 32768;
        model_on = 1;
        snap_room(1);
        engine_reset(&eng);
        api_snap_n = api_tip_n = 0;
#ifdef GARLIC_27B
        eng.park_reach = 16384, eng.park_n = 0;
#endif
        park_files(1);
        oracle_on = 1, oracle_over = 0;
        oracle_forget();
        for (int r = 0; r < (seq ? 6 : 5); r++) {
            const char* b = r < 4 ? rev_body(r, 0, NULL)
                            : seq == 0 ? rev_body(3, 0, ",{\"role\":\"assistant\",\"content\":\"Mild everywhere.\"},"
                                                        "{\"role\":\"user\",\"content\":\"And tomorrow?\"}")
                            : rev_body(r == 4 ? 4 : 2, r == 4, NULL);
            CHECK(kept_vs_whole(b, &at));
            if (r == 0) head_q = api_snap_n;
            if (r >= 4) CHECK(at == head_q && kept_read == whole_len - head_q);
            reads[seq][r][0] = kept_read, reads[seq][r][1] = oracle_read[0], reads[seq][r][2] = oracle_read[1];
        }
        CHECK(oracle_over == 0);
        if (seq == 0) continue;
        // the third step with the second one's result changed, read from the question's copy until the client leaves
        // past that result: the cache of those positions is not the tip's any more, so the third step as it was is
        // read from the question's copy, not from the tip's (the second step's, kept just before)
        CHECK(api_tip_n > head_q + 800);
        gone_at_call = 4;
        run_job(rev_body(3, 1, NULL), NULL, 0);
        gone_at_call = -1;
        CHECK(wire_n == 0 && saves == 0 && next_pos >= head_q + 900);
        oracle_forget();
        CHECK(kept_vs_whole(rev_body(3, 0, NULL), &at) && at == head_q);
    }
    oracle_on = 0;
    park_files(0);
    model_on = 0;
    snap_room(0);
    api_snap_n = api_tip_n = 0;
    eng.ctx_limit = 4096;
    if (!log) return;
    printf("instructions of %d tokens, three steps (results of %d): tokens read (now, one copy as in 1.22, one copy at "
           "every turn)\n", REV_SYS, REV_T);
    for (int seq = 0; seq < 2; seq++) {
        int sum[3] = {0, 0, 0};
        for (int r = 0; r < (seq ? 6 : 5); r++) {
            printf("  %-24s %6d %6d %6d\n", r < 5 ? names[seq][r] : "step 2 again", reads[seq][r][0], reads[seq][r][1],
                   reads[seq][r][2]);
            for (int k = 0; k < 3; k++) sum[k] += reads[seq][r][k];
        }
        printf("  %-24s %6d %6d %6d\n", "in all", sum[0], sum[1], sum[2]);
    }
}

// The files of an earlier run of the app, this model's and the other's (the package with both models: the one that
// ran before may be the other): all removed when the app starts (main.c, park_config)
static void test_park_clean(void) {
    char path[4][512];
    for (int i = 0; i < 4; i++) {
        snprintf(path[i], sizeof(path[i]), "%s%c", i < 2 ? park_path : park_other, i & 1 ? 't' : 'q');
        FILE* f = fopen(path[i], "wb");
        CHECK(f != NULL);
        if (f) fputs("an earlier run's copy", f), fclose(f);
    }
    api_park_clean();
    for (int i = 0; i < 4; i++) {
        FILE* f = fopen(path[i], "rb");
        CHECK(f == NULL);
        if (f) fclose(f);
    }
}

// What a file costs is the least of the last API_COST_N measures: one slow write (a moment the disk was busy) does not
// turn the files off for the rest of the session -- the next tip's copy is written, and the 27B's next question's
// (both spare too few tokens for the slow figure). A disk slow at every write does turn them off.
static void test_cost_spike(void) {
    int at;
    eng.ctx_limit = 32768;
    model_on = 1;
    snap_room(1);
    engine_reset(&eng);
    api_snap_n = api_tip_n = 0;
#ifdef GARLIC_27B
    eng.park_reach = 0, eng.park_n = 0;   // (no park: the question's copy in a file too)
#endif
    park_files(1);
    park_secs = 0.5, tok_secs = 0.01;
    park_costs(0.5);
    CHECK(kept_vs_whole(chain_body(0, NULL, NULL), &at) && at == -1 && saves == 1);
    int hq = api_snap_n, h;
    park_out_slow = 40;   // (this write takes 40.5 s)
    CHECK(kept_vs_whole(chain_body(1, NULL, NULL), &at) && at == hq && saves == 1 && api_tip_n > hq);
    CHECK(near(api_cost(&api_park_save), 0.5));
    park_out_slow = 0;
    h = api_tip_n;   // (1 step: 8.7 s spared, against 0.5 + 0.5 s)
    CHECK(kept_vs_whole(chain_body(2, NULL, NULL), &at) && at == h && saves == 1 && api_tip_n > h);
    CHECK(near(api_tok_s, tok_secs));   // (measured as the step was read)
    h = api_tip_n;
#ifdef GARLIC_27B
    // a new question after the slow write: its copy written (more than 1024 tokens)
    CHECK(kept_vs_whole(chain_body(2, ",{\"role\":\"assistant\",\"content\":\"All found.\"},"
                                      "{\"role\":\"user\",\"content\":\"And the coldest one?\"}", NULL), &at));
    CHECK(at == hq && saves == 1 && api_snap_n > hq && api_tip_n == 0);
    CHECK(api_q_where == API_IN_FILE && eng.park_out_n[0] == api_snap_n);
#endif
    // slow at every write: once API_COST_N writes in a row were slow, the slow figure counts, and a copy that spares
    // less reading than it (the 9B: the tip of 3 steps, 26.1 s; the 27B: the run's step 3 read whole as the question
    // changed, 38 s) is not written
    park_out_slow = 40;
    for (int i = 0; i < API_COST_N; i++) api_cost_add(&api_park_save, park_secs + park_out_slow);
    CHECK(near(api_cost(&api_park_save), 40.5));
    CHECK(kept_vs_whole(chain_body(3, NULL, NULL), &at) && saves == 0);
#ifdef GARLIC_27B
    CHECK(at == -1 && api_snap_n == 0);
#else
    CHECK(at == h && api_snap_n == hq && api_tip_n == h);
#endif
    park_files(0);
    model_on = 0;
    snap_room(0);
    api_snap_n = api_tip_n = 0;
    eng.ctx_limit = 4096;
}

// Two conversations with the same long instructions, taking turns (A, B, A): a question's copy stands for its whole
// prompt, so the other conversation's is never read (one that matched only the instructions would be)
static void test_same_instructions(void) {
    static char sys[1201], a[2048], b[2048];
    int at;
    memset(sys, 'i', 1200);
    eng.ctx_limit = 32768;
    model_on = 1;
    snap_room(1);
    engine_reset(&eng);
    api_snap_n = api_tip_n = 0;
#ifdef GARLIC_27B
    eng.park_reach = 16384, eng.park_n = 0;
#endif
    park_files(1);
    snprintf(a, sizeof(a), "{\"messages\":[{\"role\":\"system\",\"content\":\"%s\"},{\"role\":\"user\",\"content\":"
             "\"Plan a trip to Cusco.\"}],\"max_tokens\":20,\"temperature\":0}", sys);
    snprintf(b, sizeof(b), "{\"messages\":[{\"role\":\"system\",\"content\":\"%s\"},{\"role\":\"user\",\"content\":"
             "\"Plan a trip to Lima.\"}],\"max_tokens\":20,\"temperature\":0}", sys);
    for (int i = 0; i < 3; i++) {
        CHECK(kept_vs_whole(i == 1 ? b : a, &at) && at == -1 && kept_read == whole_len && saves == 1);
        CHECK(api_snap_n > 1200);
    }
    CHECK(kept_vs_whole(a, &at) && at == api_snap_n);   // (the same again: from its own copy)
    park_files(0);
    model_on = 0;
    snap_room(0);
    api_snap_n = 0;
    eng.ctx_limit = 4096;
}

// The console's disk does not say how much room it has (the app may not ask it): the copies' files are written all the
// same, and read back -- the run's steps go on from the tip's file (the 27B with no park: the question's copy in a
// file too). A file whose last write the disk refuses (seen at the close) keeps nothing: the next step reads from the
// question's copy.
static void test_room_unknown(void) {
    int at;
    eng.ctx_limit = 32768;
    model_on = 1;
    snap_room(1);
    engine_reset(&eng);
    api_snap_n = api_tip_n = 0;
#ifdef GARLIC_27B
    eng.park_reach = 0, eng.park_n = 0;
#endif
    park_files(1);
    park_free = -1;
    CHECK(kept_vs_whole(chain_body(0, NULL, NULL), &at) && at == -1 && saves == 1);
    int hq = api_snap_n;
#ifdef GARLIC_27B
    CHECK(api_q_where == API_IN_FILE && eng.park_out_n[0] == hq);
#endif
    CHECK(kept_vs_whole(chain_body(1, NULL, NULL), &at) && at == hq && saves == 1);
    CHECK(api_tip_n > hq && api_t_where == API_IN_FILE && eng.park_out_n[1] == api_tip_n);
    int h = api_tip_n, dl = disk_loads[1];
    CHECK(kept_vs_whole(chain_body(2, NULL, NULL), &at) && at == h && kept_read == whole_len - h);
    CHECK(disk_loads[1] == dl + 1 && api_tip_n > h && api_t_where == API_IN_FILE);
    close_fail = 1;   // (step 3's tip: the close fails)
    run_job(chain_body(3, NULL, NULL), NULL, 0);
    CHECK(!close_fail && !strncmp(wire, "HTTP/1.1 200 OK", 15) && api_tip_n == 0 && api_park_key[1] == 0);
    char path[512];
    api_park_path(1, path, sizeof(path));
    FILE* f = fopen(path, "rb");
    CHECK(f == NULL);
    if (f) fclose(f);
    CHECK(kept_vs_whole(chain_body(4, NULL, NULL), &at) && at == hq && kept_read == whole_len - hq);
    park_files(0);
    model_on = 0;
    snap_room(0);
    api_snap_n = api_tip_n = 0;
    eng.ctx_limit = 4096;
}

// The prompt read at every step of the run: printed once (tests/api_run_test.c's log), as the measure of the run's cost
static void tool_chain_log(void) {
    int total = 0, whole = 0;
    printf("tool chain of %d steps (T %d, R %d):", CHAIN_STEPS, CHAIN_T, CHAIN_R);
    for (int s = 0; s <= CHAIN_STEPS; s++) {
        printf(" %d", chain_steps_read[s]);
        total += chain_steps_read[s], whole += chain_prompt[s];
    }
    printf("\n  tokens read %d in all, %d if every prompt were read whole; the last prompt %d\n", total, whole,
           chain_prompt[CHAIN_STEPS]);
}

static void test_utf8(void) {
    CHECK(api_utf8_whole((const uint8_t*)"\xc3", 1) == 0);
    CHECK(api_utf8_whole((const uint8_t*)"a\xc3", 2) == 1);
    CHECK(api_utf8_whole((const uint8_t*)"\xc3\xa9", 2) == 2);
    CHECK(api_utf8_whole((const uint8_t*)"\xf0\x9f\x98", 3) == 0);
    CHECK(api_utf8_whole((const uint8_t*)"ab", 2) == 2);
}

// Every allocation of a request made to fail in turn: the client gets the whole reply, or an error with its status
// line ("HTTP/1.1 500", out of memory), or nothing; never a JSON cut short with 200, a reply to a prompt that lost
// some of its text, nor a valid request called malformed (400).
static void test_alloc_failures(void) {
    static const uint32_t sc[] = {'A' + 1, 'B' + 1, 'C' + 1};
    static const char* bodies[] = {
        "{\"messages\":[{\"role\":\"system\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"Hi <tool_call> x\"}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}],\"tools\":[{\"type\":\"function\",\"function\":"
        "{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}],"
        "\"tool_choice\":\"required\"}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Two parts, \"},"
        "{\"type\":\"text\",\"text\":\"one text.\"}]},{\"role\":\"assistant\",\"content\":\"ok\"},"
        "{\"role\":\"user\",\"content\":\"again\"}],\"max_tokens\":3}"};
    int runs = 0, whole = 0, errors = 0, silent = 0, bad = 0;
    for (int b = 0; b < 3; b++) {
        fail_alloc_at = 0;
        run_job(bodies[b], sc, 3);
        CHECK(!strncmp(wire, "HTTP/1.1 200 OK", 15));
        uint32_t want_hash = prompt_hash;
        int want_len = prompt_len_seen;
        alloc_n = 0, fail_alloc_at = 1 << 30;
        run_job(bodies[b], sc, 3);
        int total = alloc_n;
        for (int at = 1; at <= total; at++) {
            alloc_n = 0, fail_alloc_at = at;
            run_job(bodies[b], sc, 3);
            fail_alloc_at = 0;
            const char* bd = body_of(wire);
            size_t bn = strlen(bd);
            runs++;
            if (!wire_n) silent++;
            else if (!strncmp(wire, "HTTP/1.1 200 OK", 15)) {
                int ok = bn && bd[bn - 1] == '}' && strstr(bd, "\"finish_reason\"") && prompt_hash == want_hash &&
                         prompt_len_seen == want_len;
                whole += ok, bad += !ok;
                if (!ok) printf("allocation %d of %d (request %d): cut reply %.120s\n", at, total, b, bd);
            } else if (!strncmp(wire, "HTTP/1.1 500", 12) && strstr(bd, "Out of memory")) {
                errors++;
            } else {
                bad++;
                printf("allocation %d of %d (request %d): %.160s\n", at, total, b, wire);
            }
            CHECK(pos == 0);
        }
    }
    CHECK(bad == 0 && runs > 30);
    printf("allocation failures: %d runs, %d whole replies, %d out-of-memory errors, %d with nothing sent\n", runs,
           whole, errors, silent);
}

// ---- logprobs ------------------------------------------------------------------------------------------------------
// What the last reply's logprobs say: the entries' bytes joined (lp_bytes), how many (lp_count), and how many broke a
// rule (lp_bad: a number over 0, top_logprobs not top long, not most likely first, adding up to more than 1, the token's
// bytes not as its text says, the drawn token missing from a top list that should have it). The answer's text as
// the client sees it goes to lp_text; lp_null counts "logprobs": null, lp_fields every "logprobs" key.
static char lp_bytes[4096], lp_text[4096];
static int lp_count, lp_bad, lp_null, lp_fields;
static double lp_num(const JNode* pool, int obj, const char* key) {
    int k = json_get(pool, obj, key);
    return k >= 0 && pool[k].type == J_NUM ? pool[k].num : 1e9;
}
// one entry (or one of its top_logprobs): its bytes appended to out at *n; returns its logprob
static double lp_token(const JNode* pool, int x, char* out, size_t* n) {
    int b = json_get(pool, x, "bytes"), t = json_get(pool, x, "token");
    double lp = lp_num(pool, x, "logprob");
    if (b < 0 || t < 0 || pool[b].type != J_ARR || !(lp <= 0)) {
        lp_bad++;
        return lp;
    }
    size_t at = *n;
    for (int c = pool[b].first; c >= 0; c = pool[c].next)
        if (*n < sizeof(lp_bytes) - 1) out[(*n)++] = (char)(int)pool[c].num;
    Sb s;
    sb_init(&s);
    json_str_sb(pool, t, &s);
    int whole = 1;   // (whole UTF-8 characters, strictly: a lone continuation byte is not one)
    for (size_t i = at; i < *n && whole;) {
        uint8_t c = (uint8_t)out[i];
        size_t k = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        whole = k && i + k <= *n;
        for (size_t j = 1; whole && j < k; j++) whole = ((uint8_t)out[i + j] & 0xC0) == 0x80;
        i += k ? k : 1;
    }
    if (whole ? (s.n != *n - at || memcmp(s.p ? s.p : "", out + at, s.n)) : (!s.p || strncmp(s.p, "bytes:\\x", 8)))
        lp_bad++;
    sb_free(&s);
    return lp;
}
static void lp_entries(const JNode* pool, int choice, int top) {
    int f = json_get(pool, choice, "logprobs");
    if (f < 0) return;
    lp_fields++;
    if (pool[f].type == J_NULL) {
        lp_null++;
        return;
    }
    int content = json_get(pool, f, "content");
    if (content < 0 || pool[content].type != J_ARR) {
        lp_bad++;
        return;
    }
    size_t n = strlen(lp_bytes);
    for (int x = pool[content].first; x >= 0; x = pool[x].next) {
        size_t at = n;
        double lp = lp_token(pool, x, lp_bytes, &n);
        lp_count++;
        int tl = json_get(pool, x, "top_logprobs");
        if (tl < 0 || pool[tl].type != J_ARR || pool[tl].count != top) {
            lp_bad++;
            continue;
        }
        double prev = 0, sum = 0;
        int found = 0;
        for (int a = pool[tl].first; a >= 0; a = pool[a].next) {
            char buf[64];
            size_t bn = 0;
            double v = lp_token(pool, a, buf, &bn);
            if (v > prev + 1e-9 && a != pool[tl].first) lp_bad++;
            prev = v, sum += exp(v);
            if (bn == n - at && !memcmp(buf, lp_bytes + at, bn) && fabs(v - lp) < 1e-6) found = 1;
        }
        if (sum > 1.0 + 1e-5) lp_bad++;
        if (top && !found) lp_bad++;   // (the mock's drawn token is far ahead: always first)
    }
    lp_bytes[n] = 0;
}
// the last reply, whole or streamed
static void lp_read(int top) {
    lp_bytes[0] = lp_text[0] = 0;
    lp_count = lp_bad = lp_null = lp_fields = 0;
    size_t tn = 0;
    const char* p = body_of(wire);
    int stream = strstr(wire, "text/event-stream") != NULL;
    while (p && *p) {
        const char* s = p, *e = p + strlen(p);
        if (stream) {
            s = strstr(p, "data: ");
            if (!s) break;
            s += 6;
            e = strstr(s, "\n\n");
            if (!e) break;
            p = e + 2;
            if (!strncmp(s, "[DONE]", 6)) continue;
        } else {
            p = NULL;
        }
        int root;
        JNode* pool = json_parse_grow(s, (size_t)(e - s), 64, &root);
        if (!pool) {
            lp_bad++;
            continue;
        }
        int ch = json_get(pool, root, "choices");
        int c0 = ch >= 0 ? pool[ch].first : -1;
        if (c0 >= 0) {
            int m = json_get(pool, c0, stream ? "delta" : "message");
            int c = m >= 0 ? json_get(pool, m, "content") : -1;
            if (c >= 0 && pool[c].type == J_STR) {
                Sb t;
                sb_init(&t);
                json_str_sb(pool, c, &t);
                if (t.p && tn + t.n < sizeof(lp_text)) memcpy(lp_text + tn, t.p, t.n), tn += t.n;
                sb_free(&t);
            }
            lp_entries(pool, c0, top);
        }
        free(pool);
    }
    lp_text[tn] = 0;
}

// The same tokens with the field and without it (same seed); then its shape, in whole replies and in streams
static void test_logprobs_same(void) {
    static const char* bodies[] = {
        "{\"messages\":[{\"role\":\"user\",\"content\":\"tell me\"}],\"max_tokens\":40,\"temperature\":0.7,\"seed\":5%s}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"tell me\"}],\"max_tokens\":40,\"stream\":true,\"seed\":9%s}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"tell me\"}],\"max_tokens\":40,\"think\":true,\"seed\":3%s}",
    };
    static const char* extra[] = {"", ",\"logprobs\":true", ",\"logprobs\":true,\"top_logprobs\":5",
                                  ",\"logprobs\":true,\"top_logprobs\":20"};
    static const int tops[] = {0, 0, 5, 20};
    model_on = 1;
    for (int b = 0; b < 3; b++) {
        static char first[sizeof(wire)];
        int first_fed = 0;
        for (int x = 0; x < 4; x++) {
            char body[400];
            snprintf(body, sizeof(body), bodies[b], extra[x]);
            seed = 1;
            int ends = lp_ends;
            run_job(body, NULL, 0);
            CHECK(!strncmp(wire, "HTTP/1.1 200 OK", 15));
            CHECK(lp_ends == ends + (x > 0));   // (the engine's memory for them given back once, at the end)
            lp_read(tops[x]);
            // the reply's text and every token fed: the same (the ids and the "created" time aside)
            const char* t = strstr(body_of(wire), "\"choices\"");
            if (!x) {
                snprintf(first, sizeof(first), "%s", lp_text);
                first_fed = fed;
                CHECK(lp_fields == 0 && !strstr(wire, "logprobs"));   // (not asked for: no field)
            } else {
                CHECK(!strcmp(first, lp_text) && fed == first_fed);
                if (strcmp(first, lp_text)) printf("  body %d extra %d: %.80s | %.80s\n", b, x, first, lp_text);
                CHECK(lp_fields > 0 && lp_null == 0 && lp_bad == 0);
                CHECK(!strcmp(lp_bytes, lp_text));   // the entries' bytes are the answer, all of it, in order
                if (strcmp(lp_bytes, lp_text)) printf("  body %d: bytes %.80s | text %.80s\n", b, lp_bytes, lp_text);
                CHECK(lp_count > 0);
            }
            CHECK(t != NULL);
        }
    }
    model_on = 0;
}

// The engine's memory for logprobs given back once a reply, on every way out of it, and before the reply is put
// together and sent (a whole reply: nothing sent yet; a stream: not its [DONE])
static void test_logprobs_end(void) {
    static uint32_t sc[60];
    for (int i = 0; i < 60; i++) sc[i] = 'a' + 1 + i % 20;
    static const char* bodies[] = {
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":true,\"top_logprobs\":5}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":true,\"stream\":true}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":true,\"max_tokens\":3}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":true,\"max_tokens\":3,\"stream\":true}",
    };
    for (int how = 0; how < 5; how++)   // ends: by itself, engine error, client gone, Circle, the client gone early
        for (int b = 0; b < 4; b++) {
            int ends = lp_ends, stream = b & 1;
            if (how == 1) fail_engine_at = 3;
            if (how == 2) gone_after = 10;
            if (how == 3) stop_at = 2;
            if (how == 4) sends_left = 1;
            run_job(bodies[b], sc, 60);
            fail_engine_at = -1, gone_after = -1, stop_at = -1, sends_left = -1;
            CHECK(lp_ends == ends + 1);
            if (lp_ends != ends + 1) printf("  logprobs end: how %d body %d: %d calls\n", how, b, lp_ends - ends);
            if (!stream) CHECK(lp_end_wire == 0);
            else CHECK(!lp_end_done);
            if (how == 0) CHECK(stream ? strstr(wire, "data: [DONE]") != NULL : !strncmp(wire, "HTTP/1.1 200 OK", 15));
        }
    int ends = lp_ends;   // (not asked for: never)
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", sc, 60);
    CHECK(lp_ends == ends);
}

// A character split between two tokens; a reasoning (its tokens are not listed); tools (only the content's tokens)
static void test_logprobs_text(void) {
    static const uint32_t sc[] = {'A' + 1, 500, 501, 'B' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true,\"logprobs\":true,\"top_logprobs\":3}",
            sc, 4);
    lp_read(3);
    CHECK(lp_count == 4 && lp_bad == 0 && !strcmp(lp_bytes, "A\xc3\xa9" "B") && !strcmp(lp_text, lp_bytes));
    // the two halves go with the event that has the whole é
    const char* e = strstr(wire, "\"content\":\"\xc3\xa9\"");
    const char* next = e ? strstr(e, "data: ") : NULL;
    const char* h1 = e ? strstr(e, "\"token\":\"bytes:\\\\xc3\"") : NULL;
    const char* h2 = e ? strstr(e, "\"token\":\"bytes:\\\\xa9\"") : NULL;
    CHECK(h1 && h2 && next && h1 < next && h2 < next);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":true}", sc, 4);
    lp_read(0);
    CHECK(lp_count == 4 && lp_bad == 0 && !strcmp(lp_bytes, lp_text));

    // reasoning: only the answer's tokens (not the blank line after </think> either)
    for (int st = 0; st <= 1; st++) {
        run_job(st ? "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"think\":true,\"stream\":true,\"logprobs\":true}"
                   : "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"think\":true,\"logprobs\":true}",
                think_sc, THINK_SC_LEN);
        lp_read(0);
        CHECK(lp_count == 2 && lp_bad == 0 && !strcmp(lp_bytes, "OK") && !strcmp(lp_text, "OK"));
    }

    // tools: the words before a call, not the call
    int k = reply_of("Checking.\n\n" WEATHER_CALL);
    for (int st = 0; st <= 1; st++) {
        run_job(st ? "{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]," WEATHER_TOOL
                     ",\"stream\":true,\"logprobs\":true,\"top_logprobs\":2}"
                   : "{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]," WEATHER_TOOL
                     ",\"logprobs\":true,\"top_logprobs\":2}",
                reply_sc, k);
        lp_read(2);
        CHECK(strstr(wire, "\"finish_reason\":\"tool_calls\"") != NULL);
        CHECK(lp_bad == 0 && !strcmp(lp_text, "Checking.") && !strcmp(lp_bytes, "Checking."));
        if (strcmp(lp_bytes, "Checking.")) printf("  tools %d: [%s]\n", st, lp_bytes);
    }
    // a <tool_call> that turns out not to be one: held back, then sent as text, with its tokens
    k = reply_of("Hi @oops");
    for (int st = 0; st <= 1; st++) {
        run_job(st ? "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL ",\"stream\":true,\"logprobs\":true}"
                   : "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL ",\"logprobs\":true}",
                reply_sc, k);
        lp_read(0);
        CHECK(lp_bad == 0 && !strcmp(lp_bytes, lp_text) && strstr(lp_text, "<tool_call>oops") != NULL);
        if (strcmp(lp_bytes, lp_text)) printf("  held %d: [%s] [%s]\n", st, lp_bytes, lp_text);
    }
    // a reply cut inside a character (max_tokens): the half is in neither
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":2,\"logprobs\":true}", sc, 4);
    lp_read(0);
    CHECK(lp_bad == 0 && !strcmp(lp_text, "A") && !strcmp(lp_bytes, "A"));
}

// A token of several bytes that ends in the blank before a tool call (".\n\n"): listed whole, in a whole reply and in
// a stream, though the content leaves its blank out
static void test_logprobs_call(void) {
    static uint32_t sc[256];
    int n = reply_of("Checking");
    memcpy(sc, reply_sc, (size_t)n * sizeof(uint32_t));
    sc[n++] = 502;
    int m = reply_of(WEATHER_CALL);
    memcpy(sc + n, reply_sc, (size_t)m * sizeof(uint32_t));
    n += m;
    for (int st = 0; st <= 1; st++) {
        run_job(st ? "{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]," WEATHER_TOOL
                     ",\"stream\":true,\"logprobs\":true,\"top_logprobs\":2}"
                   : "{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]," WEATHER_TOOL
                     ",\"logprobs\":true,\"top_logprobs\":2}",
                sc, n);
        lp_read(2);
        CHECK(strstr(wire, "\"finish_reason\":\"tool_calls\"") != NULL);
        CHECK(lp_bad == 0 && lp_count == 9 && !strcmp(lp_text, "Checking.") && !strcmp(lp_bytes, "Checking.\n\n"));
        if (strcmp(lp_bytes, "Checking.\n\n")) printf("  call %d: [%s] %d\n", st, lp_bytes, lp_count);
    }
}

// Long replies with top_logprobs 20: a whole one past API_LP_MAX_JSON has null (its text the same); below it, all;
// a stream has no such limit and reuses the room of the entries it sent (all of them listed, in order)
static void test_logprobs_long(void) {
    enum { LONG = 3600, SHORT = 300 };
    static uint32_t sc[LONG];
    for (int i = 0; i < LONG; i++) sc[i] = 'a' + 1u + (uint32_t)(i % 26);
    sc[255] = 500, sc[256] = 501;   // (an é cut in two at the 256th entry: a stream has not sent it when it makes room)
    CHECK((size_t)LONG * 1200 > API_LP_MAX_JSON);   // (about 1.2 KB of JSON a token with 20 alternatives)
    static const char* bodies[] = {
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":4000,\"logprobs\":true,\"top_logprobs\":20}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":4000,\"stream\":true,\"logprobs\":true,"
        "\"top_logprobs\":20}",
    };
    run_job(bodies[0], sc, LONG);
    lp_read(20);
    CHECK(!strncmp(wire, "HTTP/1.1 200 OK", 15) && lp_null == 1 && lp_count == 0 && strlen(lp_text) == LONG);
    // the edge: n (100 + 60 * 20) against 4 MiB, 3226 tokens listed, 3227 not (3226's body has more JSON values than
    // the reader here takes: its entries are counted in the text)
    run_job(bodies[0], sc, 3226);
    int listed = 0;
    for (const char* p = wire; (p = strstr(p, "{\"token\":")) != NULL; p++) listed++;
    CHECK(!strstr(wire, "\"logprobs\":null") && listed == 3226 * 21);
    run_job(bodies[0], sc, 3227);
    lp_read(20);
    CHECK(lp_null == 1 && lp_count == 0 && strlen(lp_text) == 3227);
    // a long tool call: its tokens are not listed, so the cap does not count them (only "Hi" is listed)
    static uint32_t call[LONG + 64];
    int k = reply_of("Hi@\n<function=get_weather>\n<parameter=city>\n");
    memcpy(call, reply_sc, (size_t)k * sizeof(uint32_t));
    for (int i = 0; i < 3400; i++) call[k++] = 'L' + 1;
    int m = reply_of("\n</parameter>\n</function>\n#");
    memcpy(call + k, reply_sc, (size_t)m * sizeof(uint32_t));
    k += m;
    int ctx0 = eng.ctx_limit;
    eng.ctx_limit = 8192;
    for (int st = 0; st <= 1; st++) {
        run_job(st ? "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL
                     ",\"max_tokens\":4000,\"stream\":true,\"logprobs\":true,\"top_logprobs\":20}"
                   : "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL
                     ",\"max_tokens\":4000,\"logprobs\":true,\"top_logprobs\":20}",
                call, k);
        lp_read(20);
        CHECK(strstr(wire, "\"finish_reason\":\"tool_calls\"") != NULL);
        CHECK(lp_null == 0 && lp_bad == 0 && lp_count == 2 && !strcmp(lp_text, "Hi") && !strcmp(lp_bytes, "Hi"));
        if (lp_null || lp_count != 2) printf("  long call %d: null %d, %d entries\n", st, lp_null, lp_count);
    }
    eng.ctx_limit = ctx0;
    for (int st = 0; st <= 1; st++) {
        run_job(bodies[st], sc, SHORT);
        lp_read(20);
        CHECK(lp_null == 0 && lp_bad == 0 && lp_count == SHORT && strlen(lp_text) == SHORT);
        CHECK(!strcmp(lp_bytes, lp_text));
        if (lp_count != SHORT || strcmp(lp_bytes, lp_text)) printf("  long %d: %d entries, %d bad\n", st, lp_count, lp_bad);
    }
}

// No exact number (the 27B without its second block): null in a whole reply, none in a stream; the reply the same
static void test_logprobs_none(void) {
    static const uint32_t sc[] = {'H' + 1, 'o' + 1, 'l' + 1, 'a' + 1};
    lp_none = 1;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":true,\"top_logprobs\":4}", sc, 4);
    lp_read(4);
    CHECK(lp_null == 1 && lp_count == 0 && !strcmp(lp_text, "Hola"));
    CHECK(strstr(wire, "\"logprobs\":null,\"finish_reason\":\"stop\"") != NULL);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"logprobs\":true}", sc, 4);
    lp_read(0);
    CHECK(lp_count == 0 && lp_bad == 0 && !strcmp(lp_text, "Hola"));
    lp_none = 0;
    // a bad field: refused before the model runs
    int calls = engine_calls = 0;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"top_logprobs\":4}", sc, 4);
    CHECK(!strncmp(wire, "HTTP/1.1 400", 12) && engine_calls == calls);
    CHECK(lp_wrong == 0 && lp_calls > 0);   // every token's row was the one that drew it
}

// chat/logprob.h against the same sums in double, over a row as long as the 9B's (248070 logits)
static void test_logprobs_math(void) {
    enum { N = 248070 };
    static float x[N];
    uint32_t r = 12345;
    for (int i = 0; i < N; i++) {   // (logits like a model's: most far below the top, a few near it)
        r = r * 1664525u + 1013904223u;
        float u = (float)(r >> 8) / 16777216.0f;
        x[i] = -12.0f + 14.0f * u * u * u;
    }
    x[777] = 9.5f, x[200000] = 9.5f, x[5] = 9.0f;   // (a tie at the top: the lower row first)
    double m = -1e30, s = 0;
    for (int i = 0; i < N; i++) m = x[i] > m ? x[i] : m;
    for (int i = 0; i < N; i++) s += exp((double)x[i] - m);
    double lz = m + log(s);
    static const uint32_t pieces[] = {4096, 1000, N};
    static const uint32_t wants[] = {777, 5, 123456, N - 1};
    double worst = 0;
    for (int pi = 0; pi < 3; pi++)
        for (int wi = 0; wi < 4; wi++) {
            LpAcc a;
            lp_begin(&a, wants[wi], 20);
            for (uint32_t i = 0; i < N; i += pieces[pi]) lp_piece(&a, x + i, N - i < pieces[pi] ? N - i : pieces[pi], i);
            float lp, lps[20];
            uint32_t rows[20];
            int nt = lp_end(&a, &lp, rows, lps);
            CHECK(nt == 20);
            double e = fabs(lp - ((double)x[wants[wi]] - lz));
            worst = e > worst ? e : worst;
            CHECK(rows[0] == 777 && rows[1] == 200000 && rows[2] == 5);
            double sum = 0;
            for (int i = 0; i < nt; i++) {
                double ei = fabs(lps[i] - ((double)x[rows[i]] - lz));
                worst = ei > worst ? ei : worst;
                if (i) CHECK(x[rows[i]] <= x[rows[i - 1]]);
                sum += exp(lps[i]);
            }
            CHECK(sum <= 1.0);
            // the 20 largest: none left out is above the last kept
            int above = 0;
            for (int i = 0; i < N; i++) {
                int kept = 0;
                for (int j = 0; j < nt; j++) kept |= rows[j] == (uint32_t)i;
                above += !kept && x[i] > x[rows[nt - 1]];
            }
            CHECK(above == 0);
        }
    CHECK(worst < 2e-5);
    // e^x itself, over its range: the polynomial's error, and float's in x * log2(e) (relative 6e-8 of |x|, which
    // matters only for terms far below the largest)
    double rel = 0;
    for (float v = -87.0f; v <= 0.0f; v += 0.0137f) {
        double e = fabs(lp_exp(v) / exp((double)v) - 1) / (2e-7 + 1e-7 * -v);
        rel = e > rel ? e : rel;
    }
    CHECK(rel < 1);
    // the row in parts, as the engine's threads take it (lp_merge): the same alternatives, in the same order, as one
    // pass, with ties at the cut-off among 30 equal logits on both sides of every cut; the same numbers
    for (int i = 0; i < 30; i++) x[(uint32_t)((uint64_t)N * i / 30 + 3) % N] = 8.5f;
    for (int parts = 1; parts <= 7; parts++)
        for (int wi = 0; wi < 4; wi++) {
            LpAcc one, all[7];
            lp_begin(&one, wants[wi], 20);
            for (uint32_t i = 0; i < N; i += 4096) lp_piece(&one, x + i, N - i < 4096 ? N - i : 4096, i);
            for (int p = 0; p < parts; p++) {
                uint32_t r0 = p ? (uint32_t)((uint64_t)N * p / parts) & ~15u : 0;
                uint32_t r1 = p + 1 < parts ? (uint32_t)((uint64_t)N * (p + 1) / parts) & ~15u : N;
                lp_begin(&all[p], wants[wi], 20);
                for (uint32_t i = r0; i < r1; i += 4096) lp_piece(&all[p], x + i, r1 - i < 4096 ? r1 - i : 4096, i);
            }
            for (int p = 1; p < parts; p++) lp_merge(&all[0], &all[p]);
            float lp1, lp2, lps1[20], lps2[20];
            uint32_t rows1[20], rows2[20];
            int n1 = lp_end(&one, &lp1, rows1, lps1), n2 = lp_end(&all[0], &lp2, rows2, lps2);
            CHECK(n1 == 20 && n2 == 20 && !memcmp(rows1, rows2, sizeof(rows1)) && fabs(lp1 - lp2) <= 1e-6);
            for (int i = 0; i < 20; i++) CHECK(fabs(lps1[i] - lps2[i]) <= 1e-6);
            CHECK(rows2[3] == (uint32_t)((uint64_t)N * 0 / 30 + 3) && x[rows2[19]] == 8.5f);
        }
    // the engine's way (LP_BLOCKS fixed blocks, lp_block, merged in block order): 1 to 4 threads, each doing blocks
    // t, t + threads, ... in any order, and the row read through a piece or not, give the same bytes; against one pass,
    // the same rows in the same order and the numbers within the last bit
    {
        static float piece[4096];
        float ref_lp[4] = {0}, ref_lps[4][20];
        uint32_t ref_rows[4][20];
        int differ = 0;
        for (int threads = 1; threads <= LP_BLOCKS; threads++)
            for (int via = 0; via < 2; via++)
                for (int wi = 0; wi < 4; wi++) {
                    LpAcc blk[LP_BLOCKS], one;
                    for (int b = 0; b < LP_BLOCKS; b++) lp_begin(&blk[b], wants[wi], 20);
                    for (int t = threads - 1; t >= 0; t--)   // (the last thread first: the order does not matter)
                        for (int b = t; b < LP_BLOCKS; b += threads) lp_block(&blk[b], x, N, b, via ? piece : NULL);
                    for (int b = 1; b < LP_BLOCKS; b++) lp_merge(&blk[0], &blk[b]);
                    float lp, lps[20];
                    uint32_t rows[20];
                    CHECK(lp_end(&blk[0], &lp, rows, lps) == 20);
                    if (threads == 1 && !via) {   // (the bytes the others are held to)
                        ref_lp[wi] = lp;
                        memcpy(ref_lps[wi], lps, sizeof(lps));
                        memcpy(ref_rows[wi], rows, sizeof(rows));
                    }
                    differ += memcmp(&ref_lp[wi], &lp, 4) || memcmp(ref_lps[wi], lps, sizeof(lps)) ||
                              memcmp(ref_rows[wi], rows, sizeof(rows));
                    lp_begin(&one, wants[wi], 20);
                    for (uint32_t i = 0; i < N; i += 4096) lp_piece(&one, x + i, N - i < 4096 ? N - i : 4096, i);
                    float lp1, lps1[20];
                    uint32_t rows1[20];
                    CHECK(lp_end(&one, &lp1, rows1, lps1) == 20 && !memcmp(rows1, rows, sizeof(rows)));
                    CHECK(fabs(lp1 - lp) <= 1e-6);
                    for (int i = 0; i < 20; i++) CHECK(fabs(lps1[i] - lps[i]) <= 1e-6);
                }
        CHECK(differ == 0);
        // the blocks: whole 64-byte lines, in order, the whole row
        CHECK(lp_cut(N, 0) == 0 && lp_cut(N, LP_BLOCKS) == N);
        for (int b = 1; b < LP_BLOCKS; b++) CHECK(lp_cut(N, b) % 16 == 0 && lp_cut(N, b) > lp_cut(N, b - 1));
    }
    // the engine's test file, its bytes with no 0 after them: what follows them in memory is not read
    {
        static const struct { const char* s; size_t sz; int threads, copy; } cf[] = {
            {"2 07", 3, 2, 0}, {"39", 1, 3, 1}, {"1 1", 3, 1, 1}, {"9 0\n", 4, 4, 0}, {"0 5", 3, 1, 1},
            {"4", 0, 7, 7}, {"x 0", 3, 7, 7}, {"                                3", 33, 7, 7},
        };
        for (int i = 0; i < (int)(sizeof(cf) / sizeof(cf[0])); i++) {
            int threads = 7, copy = 7;
            lp_conf_parse(cf[i].s, cf[i].sz, &threads, &copy);
            CHECK(threads == cf[i].threads && copy == cf[i].copy);
            if (threads != cf[i].threads || copy != cf[i].copy) printf("  conf %d: %d %d\n", i, threads, copy);
        }
    }
    // a part with a logit that is not a number: the whole row has none
    {
        LpAcc a, b;
        lp_begin(&a, 777, 5), lp_begin(&b, 777, 5);
        lp_piece(&a, x, 1000, 0);
        float y[4] = {1, NAN, 2, 3}, lp, lps[5];
        uint32_t rows[5];
        lp_piece(&b, y, 4, 1000);
        lp_merge(&a, &b);
        CHECK(lp_end(&a, &lp, rows, lps) == -1);
    }
    // a logit that is not a number, the drawn row's or another's, in the first piece or a later one: -1 (not 0)
    for (int at = 0; at < 3; at++) {
        static float y[600];
        for (int i = 0; i < 600; i++) y[i] = (float)(i % 7) - 3.0f;
        if (at) y[at == 1 ? 10 : 450] = NAN;
        LpAcc a;
        lp_begin(&a, 10, 5);
        lp_piece(&a, y, 256, 0);
        lp_piece(&a, y + 256, 344, 256);
        float lp = 1, lps[5];
        uint32_t rows[5];
        int nt = lp_end(&a, &lp, rows, lps);
        CHECK(at ? nt == -1 : nt == 5 && lp < 0);
    }
    // lp_copy (streaming loads when built with SSE4.1, as for the console): every float, from any 4-byte alignment
    static float got[5000];
    for (int off = 0; off < 4; off++)
        for (uint32_t n = 0; n < 5000; n += 997) {
            memset(got, 0, sizeof(got));
            lp_copy(got, x + 100 + off, n);
            CHECK(!memcmp(got, x + 100 + off, (size_t)n * 4) && got[n] == 0.0f);
        }
    // the time of one row on this PC (the console: see the log line "api: logprobs of ...")
    clock_t c0 = clock();
    int reps = 50;
    float sink = 0;
    for (int k = 0; k < reps; k++) {
        LpAcc a;
        lp_begin(&a, 777, 20);
        for (uint32_t i = 0; i < N; i += 4096) lp_piece(&a, x + i, N - i < 4096 ? N - i : 4096, i);
        float lp, lps[20];
        uint32_t rows[20];
        lp_end(&a, &lp, rows, lps);
        sink += lp;
    }
    double ms = (double)(clock() - c0) * 1e3 / CLOCKS_PER_SEC / reps;
    printf("logprobs: one row of %d in %.2f ms on this PC (top 20); error %.2g, e^x relative %.2g%s\n", N, ms, worst, rel,
           sink > 0 ? "" : "");
}

int main(int argc, char** argv) {
#ifndef GARLIC_27B
    if (argc > 1) snprintf(conv_prefix, sizeof(conv_prefix), "%s/api_run_test_conv", argv[1]);
    if (argc > 1) snprintf(park_path, sizeof(park_path), "%s/api_run9_park", argv[1]);
    if (argc > 1) snprintf(park_other, sizeof(park_other), "%s/api_run9_other", argv[1]);
#else
    if (argc > 1) snprintf(park_path, sizeof(park_path), "%s/api_run27_park", argv[1]);
    if (argc > 1) snprintf(park_other, sizeof(park_other), "%s/api_run27_other", argv[1]);
#endif
    api_park_disk = 0;   // (the tests before the files' own: as without the files; those turn them on, park_files)
    test_utf8();
    for (spec_on = 0; spec_on <= 1; spec_on++) {
        test_completion();
        test_length();
        test_stream();
        test_errors();
        test_stream_error();
        test_client_gone();
        test_spec();
        test_stop();
        test_long_prompt();
        test_cut_char();
        test_think_request();
        test_think_who();
        test_think_stream();
        test_think_cut();
        test_think_room();
        test_think_history();
        test_tools();
        test_tool_results();
        test_tool_choice();
        test_usage();
        test_default_max();
        test_tools_too_long();
        test_agent_history();
        test_tool_choice_more();
        test_big_agent_request();
        test_kept_state(1);
#ifndef GARLIC_27B
        test_kept_state(2);
#endif
#ifndef GARLIC_27B
        test_pin();
        test_conv();
#if API_IDS >= 65536
        test_64k();
#endif
#endif
#ifdef GARLIC_27B
        test27_repeat_extend("");
        test27_repeat_extend(",\"temperature\":0.8,\"seed\":7");   // (a seed: the same draws either way)
        test27_repeat_extend(",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"temperature\":0.6");
        test27_repeat_extend(",\"think\":true,\"temperature\":0.6");   // (reasoning, then the answer)
        test27_tools();
        test27_floor();
        test27_chat();
        test27_rings_needed(0);
        test27_disk();
        model_on = 0;
        snap_room(0);
#endif
        for (int how = 0; how <= 6; how++) {
#ifdef GARLIC_27B
            if (how == 1 || how == 2) continue;   // (the 9B's second state and its conversation on the disk)
#else
            if (how == 6) continue;   // (the 27B's copies in files only; 5: the 9B with room for two copies)
#endif
            test_tool_chain(how);
            if (how == 0 && !spec_on) tool_chain_log();
        }
        test_reviewer_case(!spec_on);
        test_park_clean();
        test_cost_spike();
        test_same_instructions();
        test_room_unknown();
        test_alloc_failures();
        test_logprobs_same();
        test_logprobs_end();
        test_logprobs_text();
        test_logprobs_none();
        test_logprobs_call();
        test_logprobs_long();
        if (!spec_on) test_logprobs_math();
        CHECK(pos_errors == 0);          // every token went in at the position after the one before
        CHECK(ctx_errors == 0);           // and none past the context window
        CHECK(chat_begun == chat_ended);   // every request that took the screen gave it back
        CHECK(chat_replies <= chat_begun);
#ifndef GARLIC_27B
        CHECK(ws_outside == 0);   // (no copy past the end of the dictation's work memory)
#endif
    }
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
