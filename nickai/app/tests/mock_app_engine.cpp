// Mock GPU engine for running the REAL console main.cpp + garlic_backend.cpp on the host (tests/test_app.py). No GPU is involved.
// Replies with MOCK_REPLY (default "mock reply"); returns a GPU failure while the file named by MOCK_FAULT_FILE exists.
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>
extern "C" {
#include "engine.h"
#include "tokenizer.h"
}
static std::vector<uint32_t> g_reply; static size_t g_cur = 0; static long g_pos = 0; static int g_steps = 0;
static Tokenizer g_tok{}; static std::string g_tokdata; static uint32_t g_eos = 248046;
static const int PATTERN[] = {0, 1, 2, 0, 3};
static bool fault() { const char* f = getenv("MOCK_FAULT_FILE"); struct stat st; return f && stat(f, &st) == 0; }
static uint32_t g_last_next = 0; static bool g_have_next = false;
static uint32_t next_tok() { return g_cur < g_reply.size() ? g_reply[g_cur++] : g_eos; }
int eng_tail_mb = 0, eng_margin_mb = 0; int eng_ctx_blocks = 2; const char* eng_kernels_name = "kernels.bin";   // C08 globals
int eng_kv_flex = 0; char eng_kv_flex_status[192] = "off";   // KVFLEX experiment
extern "C" {
int engine_init(Engine* e, const char* dir, ProgressFn, void*) {
    FILE* f = fopen((std::string(dir) + "/tokenizer.bin").c_str(), "rb"); if (!f) return -1;
    char buf[65536]; size_t n; g_tokdata.clear(); while ((n = fread(buf, 1, sizeof buf, f)) > 0) g_tokdata.append(buf, n); fclose(f);
    if (tok_load(&g_tok, (const uint8_t*)g_tokdata.data(), g_tokdata.size())) return -1;
    std::string text = getenv("MOCK_REPLY") ? getenv("MOCK_REPLY") : "mock reply"; std::vector<uint32_t> ids(text.size() + 1);
    int k = tok_encode(&g_tok, text.c_str(), ids.data(), (int)ids.size()); ids.resize(k > 0 ? k : 0); g_reply = ids;
    const size_t arena_mib = getenv("MOCK_ARENA_MIB") ? strtoul(getenv("MOCK_ARENA_MIB"), nullptr, 10) : 8;
    *e = Engine{}; e->mem_size = arena_mib << 20;
    if (const char* bad = getenv("MOCK_LOAD_FAULT")) if (strstr(dir, bad)) { e->mem = (uint8_t*)calloc(1, 64); snprintf(e->error, sizeof e->error, "mock shape %d", 7); return -1; }
    e->mem = (uint8_t*)calloc(1, e->mem_size);
    if (!e->mem) return -1;
    e->next = 4096;
    e->ctx_limit = e->max_seq = getenv("MOCK_CTX") ? (uint32_t)atoi(getenv("MOCK_CTX")) : 16384;
    e->eos = 248046; e->eos2 = 248044; e->im_start = 248045; e->im_end = 248046; g_eos = e->eos; return 0;
}
// The head carries each token through the hidden rows. The tail verifies the
// rows survived transport before passing those tokens to the scripted decoder.
int engine_stage_init(Engine* e, const char* dir, uint32_t l0, uint32_t l1, ProgressFn fn, void* user) {
    if (engine_init(e, dir, fn, user)) return -1;
    FILE* f = fopen((std::string(dir) + "/model.idx").c_str(), "rb");
    if (!f) return -1;
    uint32_t header[56]; size_t count = fread(header, 4, 56, f); fclose(f);
    if (count != 56 || l0 >= l1 || l1 > header[1]) return -1;
    if (memcmp(header, "PMD1", 4) == 0) {
        e->arch = static_cast<DecoderArch>(header[48]); e->eos = e->im_end = header[9]; e->eos2 = header[10];
        e->im_start = header[55]; g_eos = e->eos;
    }
    e->n_layers = header[1]; e->hidden = header[2]; e->l0 = l0; e->l1 = l1;
    return 0;
}
int engine_stage_init_packed(Engine* e, const char* dir, uint32_t a, uint32_t b, uint64_t bytes) {
    return bytes ? engine_stage_init(e, dir, a, b, nullptr, nullptr) : -1;
}
int engine_stage_run(Engine* e, const uint32_t* tokens, const float* in, float* out, uint32_t n,
                     uint32_t pos, float t, uint32_t seed, uint32_t* next) {
    if (fault() || pos != g_pos) return -1;
    std::vector<uint32_t> ids(n);
    for (unsigned i = 0; i < n; ++i) {
        const size_t offset = size_t(i) * e->hidden;
        if (tokens) ids[i] = tokens[i];
        else {
            if (in[offset + 2] != float(pos+i) || in[offset + 3] != 0.375f) return -1;
            ids[i] = uint32_t(in[offset]) + 1024 * uint32_t(in[offset+1]);
        }
        if (out) {
            out[offset] = float(ids[i] % 1024); out[offset+1] = float(ids[i] / 1024);
            out[offset+2] = float(pos+i); out[offset+3] = 0.375f;
        }
    }
    if (next) return engine_run(e, ids.data(), n, pos, t, seed, next);
    g_pos += n; return 0;
}
void engine_reset(Engine*) { g_pos = 0; g_have_next = false; }
int engine_run(Engine*, const uint32_t* tk, int n, int pos0, float, uint32_t, uint32_t* next) {
    if (fault()) return -1;
    if (pos0 != g_pos) return -2;   // position desync is a hard failure the tests will see
    // A plain decode step (the 4B has no MTP head) feeds back the one token it just drew; anything else is prefill, which restarts the scripted reply.
    bool decode = n == 1 && g_have_next && tk[0] == g_last_next;
    g_pos += n; if (!decode) g_cur = 0;
    *next = next_tok(); g_last_next = *next; g_have_next = true; return 0;
}
int engine_spec_step(Engine*, uint32_t, int pos, float, uint32_t, int max_new, uint32_t* out, int* ne, uint32_t* next) {
    if (fault()) return -1;
    if (pos != g_pos) return -2;
    g_pos++; int a = PATTERN[g_steps++ % 5]; if (a > max_new - 1) a = max_new - 1; if (a < 0) a = 0;
    if (g_cur >= g_reply.size()) a = 0; else if (a > (int)(g_reply.size() - g_cur)) a = (int)(g_reply.size() - g_cur);
    for (int i = 0; i < a; i++) out[i] = next_tok();
    g_pos += a; *ne = a; *next = next_tok();
    return 0;
}
int spec_init(Engine*, const char* dir) {   // the real engine fails here without mtp.idx: a bundle without an MTP head must never reach it
    struct stat st; return stat((std::string(dir) + "/mtp.idx").c_str(), &st) == 0 ? 0 : -1;
}
int spec_load(Engine*, uint64_t, uint64_t, int) { return 0; }
int spec_active(const Engine*) { return 1; }
int engine_loops(Engine*, int) { return 0; }
uint64_t engine_state_size(const Engine*) { return sizeof g_pos; }   // the mock's whole state is its position
void engine_state_host(Engine*, uint8_t* p, int save) { if (save) memcpy(p, &g_pos, sizeof g_pos); else { memcpy(&g_pos, p, sizeof g_pos); g_have_next = false; } }
void spec_stats_reset(void) {}
}
