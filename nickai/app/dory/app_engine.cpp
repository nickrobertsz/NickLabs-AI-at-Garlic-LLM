// The PS4 app on the PC with the real Dory engine code behind it (engine_host.cpp): main.cpp + garlic_backend.cpp + this.
#include "engine_host.cpp"
int eng_tail_mb = 0, eng_margin_mb = 0, eng_ctx_blocks = 2, eng_kv_flex = 0; const char* eng_kernels_name = "kernels.bin"; char eng_kv_flex_status[192] = "off";
extern "C" {
int engine_init(Engine* e, const char* dir, ProgressFn, void*) { Engine* o = host_open(dir, 4448); if (!o) return -1; *e = *o; e->eos = e->im_end = 11; e->eos2 = 2; return 0; }
void engine_reset(Engine* e) { dory_reset(e); }
int engine_run(Engine* e, const uint32_t* t, int n, int pos, float, uint32_t seed, uint32_t* next) { return dory_run(e, t, n, pos, 0, seed, next); }   // always greedy
int engine_stage_init(Engine*, const char*, uint32_t, uint32_t, ProgressFn, void*) { return -1; }
int engine_stage_init_packed(Engine*, const char*, uint32_t, uint32_t, uint64_t) { return -1; }
int engine_stage_run(Engine*, const uint32_t*, const float*, float*, uint32_t, uint32_t, float, uint32_t, uint32_t*) { return -1; }
int engine_spec_step(Engine*, uint32_t, int, float, uint32_t, int, uint32_t*, int*, uint32_t*) { return -1; }
uint64_t engine_state_size(const Engine* e) { return dory_state_size(e); }
void engine_state_host(Engine* e, uint8_t* p, int save) { dory_state_host(e, p, save); }
int spec_init(Engine*, const char*) { return -1; }
int spec_load(Engine*, uint64_t, uint64_t, int) { return -1; }
int spec_active(const Engine*) { return 0; }
void spec_stats_reset(void) {}
}
