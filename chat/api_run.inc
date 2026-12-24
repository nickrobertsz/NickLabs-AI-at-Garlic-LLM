// OpenAI-compatible API jobs (api.c queues them; included in main.c, so it sees the engine and the conversation).
// A job runs on the model between the chat's turns: the request's messages are the whole conversation, so the
// conversation on screen is cleared, and the reply is written to the connection (whole, or as server-sent events).
// The reply is generated as the chat generates its own: several tokens per step with the MTP head where the app has
// it (GARLIC_SPEC), and Circle on the controller stops it. What the screen shows meanwhile is main.c's part
// (api_chat_begin / _reply / _step / _end).
//
// The prompt is Qwen3.5's chat template (its chat_template.jinja): the messages trimmed, tools in the system message,
// tool results in user turns, the reasoning of the turns after the question kept.
//
// Reasoning works as in the chat (main.c, think_one): the turn opens <think> and the model reasons at THINK_T for up
// to think_cap tokens, then answers; if it has not closed </think> by then, Qwen's closing sentence and </think> are
// fed. The reasoning goes to the client apart from the answer (reasoning_content), and max_tokens counts the answer
// only. Whether a reply reasons: the last user message's /think or /no_think, else the request's own field
// (api_chat_parse), else the console's setting (R3). Without max_tokens the answer may use the rest of the context
// window (an agent's reply may be a long tool call), and reasoning starts only with API_ANSWER_MIN left for it.
//
// Tools: the model writes <tool_call> blocks (api_proto.c reads them into OpenAI's tool_calls). Streamed text stops
// at the first <tool_call>; the calls go out whole at the end. The tools' JSON is part of the prompt, so it counts
// toward the context window and prompt_tokens like the messages.
//
// The request's JSON pool (up to 4 MiB for a big agent request) is freed once the prompt is written; the reply's
// tool calls are read with the request read again, at the end.
//
// The prompt's beginning is kept between requests (a client sends the whole conversation every time): after the
// prompt is read up to its last "<|im_start|>assistant\n", the Gated DeltaNet state there is copied into the
// dictation's work memory (as the chat's reasoning does, think_save), with the ids it stands for (api_snap_ids). A
// next request that begins with those same ids starts from the copy and reads only the rest. Attention layers keep
// their cache by position, so they need no copy. Anything else that runs the model or uses that memory (the chat,
// dictation, voice, Python) sets api_snap_n to 0.
//
// Two copies, so that no run of requests reads more than with one: the question's (api_snap_n), kept where a
// request's turn is not a tool call's or where its prompt began with neither copy, as before 1.23; and the tip's
// (api_tip_n), kept at every turn of a run of tool calls that went on from a copy. The tip's ids begin with the
// question's (api_snap_ids holds both). The run's next request reads only its last call and results, from the tip; a
// new question (the template drops the run's reasoning, so its prompt leaves the run at the question's turn), or a
// step the client changed, reads from the question's copy. The 9B keeps the question's copy in the dictation's work
// memory, as before 1.23, and the tip's there too when both fit (they do not on the console: one copy takes 50 of its
// 55 MiB); else the tip's goes to a file, as the 27B's past the park's floor (below), so that the question's copy never
// leaves memory.
//
// The 27B has no dictation memory: a copy is the engine's parked state (engine_park_save), at the top of the context
// cache, with the windowed layers' rings too (the reply after the copy's place overwrites them). It lasts while
// nothing writes before it or past its floor (16384 positions with the 32K cache: the copy is larger than the cache's
// last block); the engine drops it then. The park holds one copy: when a run's first tip takes it, the question's copy
// goes to a file first (API_PARK_PATH "q", about 59 MiB, once per question), read where the state lives just after it
// was put back (engine_park_runs). A copy past the floor, or with a cache that has no park (16K, 8K), goes to a file
// too ("t" for a tip). A file is written only when the reading it saves takes longer than writing and reading it back
// (api_park_worth, with the times measured as the app goes), and not where the disk says it has no room (the
// console's does not say: there it is written all the same, as the 9B's conversation files are). It is checked
// by its CRC-32 and by a key that names that save, and stands while nothing writes a position before it; otherwise
// the prompt is read from the other copy, or whole. The files (both models') are removed when the app starts. The
// 27B reads every piece of a prompt with the same seed, so a reply with a seed does not depend on where the reading
// began.
//
// The 9B with a second block of GPU memory keeps a second state (engine_pin_save, a buffer of its own in the engine's
// block): the state where the prompt's first system message ends -- with tools, the message that holds them. An
// agent's instructions and tools are the same in every request and thousands of tokens long, while its conversation
// changes (a new task, a history the client cut): then the copy above does not match, and the prompt is read from the
// end of the instructions on. That state lasts until something writes a position before it (the engine drops it,
// engine_kv_touch), so the chat, dictation or the voice do not spoil it unless they run the model from the start.
//
// The 9B also keeps the first copy on the disk (conv_disk.h): after a request is answered, the state of its copy and
// the attention cache of the positions before it go to a file (a turn more of the same conversation only adds its new
// positions and a new state). A later prompt that begins with a conversation kept there -- after the app started
// again, or after another conversation took the model in between -- has both read back (seconds) instead of being
// read again from its first token (minutes for a long one). A few conversations at most, within a fixed quota, the
// least recently used one leaving first; prompts shorter than api_conv_min tokens are not worth the file.

#if defined(GARLIC_27B) || defined(GARLIC_4B)
#define API_IDS 32768             // tokens a job's prompt may have: the longest context of the app
#else
#define API_IDS 65536             // (the 9B's context with a second block of GPU memory)
#endif
#define API_TAIL 128              // kept free for the assistant's turn after the messages (and a named tool's start)
#define API_THINK_MIN 64          // the least reasoning worth starting; with less room the reply comes without
#define API_ANSWER_MIN 512        // without max_tokens: the room reasoning leaves for the answer at least
#define API_CHUNK 256             // tokens read per engine call: a client that leaves or Circle stops a long prompt
#define API_LOOK 32               // tokens between two looks at a connection that nothing is sent to meanwhile
static uint32_t api_ids[API_IDS];        // the prompt of a job
static uint32_t api_snap_ids[API_IDS];   // the ids the saved state stands for (api_snap_n of them, main.c)
static int api_sys_end;                  // where the prompt's first system message ends (api_prompt; 0: it has none)
static int api_tip_n;                    // the tip's copy: its positions (0: none; it counts only with api_snap_n)
#ifdef GARLIC_27B
#ifndef API_PARK_PATH
#define API_PARK_PATH "/data/garlic_park27"   // its files: ...q (the question's copy), ...t (a tip's)
#endif
#ifndef API_PARK_OTHER
#define API_PARK_OTHER "/data/garlic_park9"   // (the other model's files: the package with both models)
#endif
#define API_TOK_FIRST (1.0 / 30)         // s per token of a prompt read, until measured
#else
#ifndef API_PARK_PATH
#define API_PARK_PATH "/data/garlic_park9"    // its file: ...t (a tip's; the question's copy stays in memory)
#endif
#ifndef API_PARK_OTHER
#define API_PARK_OTHER "/data/garlic_park27"
#endif
#define API_TOK_FIRST (1.0 / 80)
#endif
#ifndef API_PARK_FREE
#define API_PARK_FREE(path) conv_free_at(path)
#endif
#define API_PARK_STEP 128                // tokens a file must save at least: a tip's (the run's next step reads them)
#define API_PARK_ALONE 1024              // ... a question's that is not in a run (a next request may never come)
#define API_PARK_FIRST 1.0               // s to write a copy, or to read it back, until measured
#define API_COST_N 4                     // measures of each that count (the least of them)
static int api_park_disk = 1;            // main.c: /data/garlic_park27.txt "0" turns the files off
static int api_park_reserve = 1024;      // MiB of the disk that stay free whatever is kept
enum { API_IN_PARK, API_IN_FILE };       // (API_IN_PARK: in memory, the 27B's park or the 9B's work memory)
static int api_q_where, api_t_where;     // where the question's copy and the tip's are
static uint64_t api_park_key[2];         // each file's last save (conv_blob_save): the question's, the tip's
static unsigned api_park_saves;
// What a file costs and what it saves, as measured since the app started: seconds to write a copy and to read it back
// (the least of the last API_COST_N measures, so that one slow moment of the disk does not turn the files off for the
// rest of the session), and per token of a prompt read (the last measure)
typedef struct {
    double s[API_COST_N];
    int n;
} ApiCost;
static ApiCost api_park_save, api_park_load;
static double api_tok_s = API_TOK_FIRST;
#ifndef GARLIC_27B
#define API_PIN_MIN 256                  // the shortest instructions worth a state of their own
static uint32_t api_pin_ids[API_IDS];    // the ids the second state stands for
static int api_pin_n;                    // how many (0: none); the engine's pin_n says whether it still stands
// The conversation on the disk. main.c sets the four numbers from /data/garlic_conv.txt before the first request.
#ifndef API_CONV_PREFIX
#define API_CONV_PREFIX "/data/garlic_conv"   // its files: garlic_conv0.pt, garlic_conv0.kv, ... garlic_conv.use
#endif
static int api_conv_reserve = 1024;      // MiB of the disk that stay free whatever is kept
static int api_conv_slots = 2;           // conversations kept at most (0: nothing is kept on the disk)
static int api_conv_quota = 768;         // MiB all their files may take together
static int api_conv_min = 1024;          // tokens of the shortest state worth keeping there
static Conv api_conv;
static int api_conv_state;               // 0: not opened yet, 1: open, -1: off (this cache is not one that is kept)
static int api_conv_n;                   // api_snap_n when the copy last went to the disk or came from it (0: neither)
static const char* app_version(void);    // (main.c: the version Settings shows)
#endif

// Qwen's tool tokens, by their place after <|im_start|> in its vocabulary
#define TOOL_CALL (IM_START + 13)        // <tool_call>
#define TOOL_CALL_END (IM_START + 14)    // </tool_call>
#define TOOL_RESP (IM_START + 21)        // <tool_response>
#define TOOL_RESP_END (IM_START + 22)    // </tool_response>

// How many bytes at the start of p (n) are whole UTF-8 characters (the rest waits for the next token).
static size_t api_utf8_whole(const uint8_t* p, size_t n) {
    size_t i = n;
    for (int back = 1; back <= 4 && i > 0; back++) {
        i--;
        uint8_t c = p[i];
        if ((c & 0xC0) == 0x80) continue;   // a continuation byte: keep looking for its lead byte
        size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        return back < (int)need ? i : n;
    }
    return n;
}

// Where a "<tool_call>" that may still be coming begins at the end of p (n bytes), or n: text before it can be sent.
static size_t api_tool_prefix(const char* p, size_t n) {
    static const char tag[] = "<tool_call>";
    size_t start = n > sizeof(tag) - 1 ? n - (sizeof(tag) - 1) : 0;
    for (size_t i = start; i < n; i++)
        if (p[i] == '<' && !memcmp(p + i, tag, n - i)) return i;
    return n;
}

// The first n bytes of p without the spaces and line breaks at their end.
static size_t api_trim_end(const char* p, size_t n) {
    while (n && (p[n - 1] == ' ' || p[n - 1] == '\n' || p[n - 1] == '\r' || p[n - 1] == '\t')) n--;
    return n;
}

static int api_oom;   // a request's prompt could not be written whole for want of memory (api_job answers 500)

// Text into ids, with the tool tags as Qwen's special tokens (the tokenizer reads them as plain text).
static int api_encode_text(uint32_t* ids, int n, int max, const char* text) {
    static const struct {
        const char* tag;
        size_t len;
        uint32_t off;
    } tags[] = {{"<tool_call>", 11, 13}, {"</tool_call>", 12, 14}, {"<tool_response>", 15, 21}, {"</tool_response>", 16, 22}};
    const char* p = text;
    Sb span;
    sb_init(&span);
    while (*p && n < max) {
        const char* best = NULL;
        int bk = -1;
        for (int k = 0; k < 4; k++) {
            const char* hit = strstr(p, tags[k].tag);
            if (hit && (!best || hit < best)) best = hit, bk = k;
        }
        if (!best) {
            n = encode_into(ids, n, max, p);
            break;
        }
        if (best > p) {
            span.n = 0;
            sb_add(&span, p, (size_t)(best - p));
            if (span.oom) {
                api_oom = 1;
                break;
            }
            n = encode_into(ids, n, max, span.p);
        }
        if (n < max) ids[n++] = IM_START + tags[bk].off;
        p = best + tags[bk].len;
    }
    sb_free(&span);
    return n;
}

// one server-sent event; -1 if the client went away
static int api_send_event(int fd, const char* json) {
    Sb s;
    sb_init(&s);
    sb_str(&s, "data: ");
    sb_str(&s, json);
    sb_str(&s, "\n\n");
    int r = s.p && !s.oom ? api_send(fd, s.p, s.n) : -1;
    sb_free(&s);
    return r;
}

// ---- logprobs (the request's logprobs and top_logprobs) -----------------------------------------------------------
// Each token of the answer, as it is written, gets its log-probability and the top_logprobs most likely tokens from
// the engine (engine_logprobs: the logits row it was drawn from, read out of GPU memory, so only when asked). They are
// kept with where the token's bytes are in the reply's text, and go out with that text: in a stream, with the piece
// that completes them; in a whole reply, those of its content. The reasoning's tokens have none. When the engine has
// no exact number (the 27B without a second block of GPU memory) the reply says "logprobs": null.
typedef struct {
    uint32_t token, start, end;   // the token, and its bytes in the reply's text: [start, end)
    float logprob;
} ApiLp;
static struct {
    int on, top, failed, stream;
    ApiLp* e;               // the answer's tokens so far (n of them, room for cap); top alternatives each in alt_*
    uint32_t* alt_id;
    float* alt_lp;
    int n, cap, sent;       // sent: the first ones, already streamed (or left out: not content)
    const Sb* text;         // the reply's text
    size_t base;            // a stream: where in the text the first byte still to be sent (pend's) is
    int at_call;            // a stream: the piece being sent is the text before a tool call (api_lp_json's cut)
    int counted;            // the tokens noted outside a tool call (a call's are not listed): what the cap counts
    int noted, listed;      // the tokens worked out, and those written in the reply (n restarts in a stream)
    double secs;            // time spent in engine_logprobs
    int ended;              // engine_logprobs_end called: the engine's memory for them given back, its line in eng_line
    char eng_line[400];
} api_lp;

// The engine done with the reply's logprobs, once the last token is drawn: its memory for them given back before the
// reply is put together (a whole reply's JSON can take MiBs), its line kept for api_lp_report
static void api_lp_engine_end(void) {
    if (!api_lp.on || api_lp.ended) return;
    api_lp.ended = 1;
    engine_logprobs_end(&eng, api_lp.eng_line, sizeof(api_lp.eng_line));
}

// The reply's logprobs in the log, at its end: how many, and what they cost
static void api_lp_report(void) {
    if (!api_lp.on) return;
    api_lp_engine_end();   // (if not yet)
    if (api_lp.noted)
        say("api: logprobs of %d tokens, %d listed, in %.0f ms (%.2f ms a token); engine: %s", api_lp.noted,
            api_lp.listed, api_lp.secs * 1e3, api_lp.secs * 1e3 / api_lp.noted, api_lp.eng_line);
}

static void api_lp_begin(const ChatRequest* cr, const Sb* text) {
    memset(&api_lp, 0, sizeof(api_lp));
    api_lp.on = cr->logprobs;
    api_lp.top = cr->top_logprobs;
    api_lp.stream = cr->stream;
    api_lp.text = text;
    api_lp.base = text->n;   // (a reply that begins with the call tool_choice asked for: its text is not streamed)
}

static void api_lp_free(void) {
    free(api_lp.e);
    free(api_lp.alt_id);
    free(api_lp.alt_lp);
    api_lp.e = NULL, api_lp.alt_id = NULL, api_lp.alt_lp = NULL;
}

// Token t of the answer, drawn from row k of the engine's last draw, whose bytes go to [start, end) of the text
// (in_call: inside a tool call)
static void api_lp_note(uint32_t t, int k, size_t start, size_t end, int in_call) {
    if (!api_lp.on || api_lp.failed) return;
    int top = api_lp.top;
    if (!api_lp.stream && !in_call && (size_t)(++api_lp.counted) * (100 + 60 * (size_t)top) > API_LP_MAX_JSON) {
        api_lp.failed = 1;   // (their JSON, and its copy in the reply, would take too much memory)
        say("api: logprobs: a whole reply of over %d tokens with top_logprobs %d (over %d MiB); the reply has none "
            "(a stream has no such limit)", api_lp.counted - 1, top, API_LP_MAX_JSON >> 20);
        api_lp_free();
        return;
    }
    if (api_lp.n == api_lp.cap && api_lp.sent > 0) {   // a stream: the entries sent make room
        int keep = api_lp.n - api_lp.sent;
        memmove(api_lp.e, api_lp.e + api_lp.sent, (size_t)keep * sizeof(ApiLp));
        if (top) {
            memmove(api_lp.alt_id, api_lp.alt_id + (size_t)api_lp.sent * top, (size_t)keep * top * sizeof(uint32_t));
            memmove(api_lp.alt_lp, api_lp.alt_lp + (size_t)api_lp.sent * top, (size_t)keep * top * sizeof(float));
        }
        api_lp.n = keep, api_lp.sent = 0;
    }
    if (api_lp.n == api_lp.cap) {
        int cap = api_lp.cap ? api_lp.cap * 2 : 256;
        ApiLp* e = realloc(api_lp.e, (size_t)cap * sizeof(ApiLp));
        if (e) api_lp.e = e;
        uint32_t* ai = e && top ? realloc(api_lp.alt_id, (size_t)cap * top * sizeof(uint32_t)) : NULL;
        if (ai) api_lp.alt_id = ai;
        float* al = ai ? realloc(api_lp.alt_lp, (size_t)cap * top * sizeof(float)) : NULL;
        if (al) api_lp.alt_lp = al;
        if (!e || (top && !al)) {
            api_lp.failed = 1;
            say("api: logprobs: out of memory after %d tokens; the reply has none", api_lp.n);
            return;
        }
        api_lp.cap = cap;
    }
    ApiLp* x = &api_lp.e[api_lp.n];
    uint32_t ids[API_TOP_LOGPROBS];
    float lps[API_TOP_LOGPROBS];
    int nt = 0;
    double t0 = now();
    int r = engine_logprobs(&eng, k, t, top, &x->logprob, ids, lps, &nt);
    api_lp.secs += now() - t0;
    if (r || nt != (top < API_TOP_LOGPROBS ? top : API_TOP_LOGPROBS)) {
        api_lp.failed = 1;
        say("api: logprobs: no exact number for token %u (row %d of the last draw); the reply has none", t, k);
        return;
    }
    x->token = t, x->start = (uint32_t)start, x->end = (uint32_t)end;
    for (int i = 0; i < nt; i++) api_lp.alt_id[(size_t)api_lp.n * top + i] = ids[i], api_lp.alt_lp[(size_t)api_lp.n * top + i] = lps[i];
    api_lp.n++, api_lp.noted++;
}

// A token's text for the logprobs: its bytes, the tool tags and the turn's and reasoning's tags as they are written
// (another special token: none)
static int api_lp_piece(uint32_t id, const uint8_t** b) {
    const char* s = id == TOOL_CALL ? "<tool_call>" : id == TOOL_CALL_END ? "</tool_call>" : id == IM_END ? "<|im_end|>"
                  : id == IM_START ? "<|im_start|>" : id == THINK ? "<think>" : id == THINK_END ? "</think>" : NULL;
    if (s) {
        *b = (const uint8_t*)s;
        return (int)strlen(s);
    }
    int nb = tok_piece(&tok, id, b);
    if (nb > 0 && *b) return nb;
    *b = (const uint8_t*)"";
    return 0;
}

// The entries, joined with commas, of the tokens (from the first not sent yet) whose bytes end in [from, to] of the
// text (a token cut by a piece goes with the piece that ends it); those that end before from are left out (text that
// was not sent: the blank before a tool call). at_call: the text ends at a tool call, so a token that begins before
// to goes too, whole, though its last bytes are the blank that the content leaves out (".\n\n"
// before the call).
static void api_lp_json(Sb* out, size_t from, size_t to, int at_call) {
    const Sb* text = api_lp.text;
    int top = api_lp.top, any = 0;
    for (; api_lp.sent < api_lp.n; api_lp.sent++) {
        const ApiLp* x = &api_lp.e[api_lp.sent];
        if (x->end < from || (x->end == from && x->start < from)) continue;
        if (x->end > to && !(at_call && x->start < to)) break;
        ApiLpToken tk = {(const uint8_t*)text->p + x->start, (int)(x->end - x->start), x->logprob}, alt[API_TOP_LOGPROBS];
        Sb ab;   // (the alternatives' bytes, copied: a token's piece may sit in a buffer that the next one reuses)
        sb_init(&ab);
        size_t at[API_TOP_LOGPROBS];
        for (int i = 0; i < top; i++) {
            size_t j = (size_t)api_lp.sent * top + i;
            const uint8_t* b;
            alt[i].nb = api_lp_piece(api_lp.alt_id[j], &b);
            at[i] = ab.n;
            sb_add(&ab, (const char*)b, (size_t)alt[i].nb);
            alt[i].logprob = api_lp.alt_lp[j];
        }
        for (int i = 0; i < top; i++) alt[i].bytes = (const uint8_t*)(ab.p ? ab.p : "") + at[i];
        if (any) sb_str(out, ",");
        if (ab.oom) out->oom = 1;
        else api_json_logprob(out, &tk, alt, top);
        sb_free(&ab);
        any = 1, api_lp.listed++;
        if (!api_lp.stream && out->n > API_LP_MAX_JSON) out->oom = 1;   // (a whole reply: null instead)
    }
}

// The first `upto` bytes of pend that are whole characters as one event (reasoning or answer), taken out of pend;
// -1 if the client went away.
static int api_stream_piece(int fd, const char* id, const char* model, long long created, Sb* pend, size_t upto,
                            int reasoning) {
    // (at a tool call, a piece with no text left still takes the entry of a token that began in the text sent before
    // and ends in the blank left out: ".\n\n")
    int lp_tail = !reasoning && api_lp.at_call && api_lp.on && !api_lp.failed && api_lp.sent < api_lp.n &&
                  api_lp.e[api_lp.sent].start < api_lp.base;
    if (!upto && !lp_tail) return 0;
    size_t whole = api_utf8_whole((const uint8_t*)pend->p, upto);
    if (!whole && !lp_tail) return 0;
    Sb ev, lp;
    sb_init(&ev);
    sb_init(&lp);
    if (!reasoning && api_lp.on && !api_lp.failed) {   // (the answer's tokens that this piece completes)
        api_lp_json(&lp, api_lp.base, api_lp.base + whole, api_lp.at_call);
        api_lp.base += whole;
    }
    if (reasoning) api_json_chunk(&ev, id, model, created, NULL, pend->p, whole, "", 0, NULL);
    else api_json_chunk_lp(&ev, id, model, created, NULL, "", 0, pend->p, whole, NULL, lp.p, lp.oom ? 0 : lp.n);
    int r = ev.p && !ev.oom && !lp.oom ? api_send_event(fd, ev.p) : -1;
    sb_free(&ev);
    sb_free(&lp);
    memmove(pend->p, pend->p + whole, pend->n - whole);
    pend->n -= whole;
    pend->p[pend->n] = 0;
    return r;
}

static int api_role_is(const char* role, const char* r) { return !strcmp(role, r); }

// The role a message is read with: system (developer too), assistant, tool; anything else is the user's.
static void api_role(char* role) {
    if (api_role_is(role, "developer")) strcpy(role, "system");
    if (!api_role_is(role, "system") && !api_role_is(role, "assistant") && !api_role_is(role, "tool"))
        strcpy(role, "user");
}

// The messages of the prompt, as Qwen3.5's chat template writes them (see the top of this file). The last user
// message's reasoning switch is taken out of its text (into *think_switch: 1, 0 or -1, see api_think_switch).
// *tool_turn is 1 if the conversation ends with tool results. Returns the number of ids, -1 if a message is
// malformed, -3 if an assistant message's tool_calls are, or -2 if the messages do not fit API_IDS. The limit counts
// tokens, not bytes: a long conversation may use the whole context. (Every token stands for one byte or more, so the
// turn after the messages fits API_TAIL.)
static int api_prompt(const JNode* pool, const ChatRequest* cr, int* think_switch, int* tool_turn) {
    const int cap = API_IDS - API_TAIL;   // where the messages must end
    int has_tools = cr->n_tools > 0 && cr->tool_choice != TOOL_NONE;
    int n = 0, i = 0, query = -1;
    *think_switch = -1;
    *tool_turn = 0;
    api_sys_end = 0;
    // the question this reply answers: the last user message that is not only tool results
    for (int m = pool[cr->messages].first; m >= 0; m = pool[m].next, i++) {
        Sb c;
        sb_init(&c);
        char role[16] = "user";
        if (api_message(pool, m, role, sizeof(role), &c) == 0) {
            if (c.oom) api_oom = 1;   // (which message is the question would be a guess)
            api_role(role);
            api_trim(&c);
            int results = c.n >= 31 && !strncmp(c.p, "<tool_response>", 15) && !strcmp(c.p + c.n - 16, "</tool_response>");
            if (api_role_is(role, "user") && !results) query = i;
        }
        sb_free(&c);
    }
    int m = pool[cr->messages].first;
    i = 0;
    if (has_tools) {   // the tools' system message, with the request's own system text after it
        Sb sys, own;
        sb_init(&sys);
        sb_init(&own);
        char role[16] = "user";
        int own_ok = m >= 0 && api_message(pool, m, role, sizeof(role), &own) == 0;
        if (own_ok) api_role(role);
        if (own.oom) api_oom = 1;   // (never a system message left out)
        if (own_ok && api_role_is(role, "system")) {   // (it goes in this message: the loop below skips it)
            m = pool[m].next;
            i++;
            api_trim(&own);
        } else {
            own.n = 0;
        }
        api_system_tools(pool, cr, own.n ? own.p : "", &sys);
        sb_free(&own);
        if (sys.oom) {
            sb_free(&sys);
            return -4;
        }
        api_ids[n++] = IM_START;
        n = encode_into(api_ids, n, cap, "system\n");
        n = api_encode_text(api_ids, n, cap, sys.p);
        sb_free(&sys);
        if (n + 2 > cap) return -2;
        api_ids[n++] = IM_END;
        n = encode_into(api_ids, n, cap, "\n");
        api_sys_end = n;
    }
    int in_results = 0;   // inside the user turn that holds tool results
    for (; m >= 0; m = pool[m].next, i++) {
        Sb content, calls, reasoning;
        sb_init(&content);
        sb_init(&calls);
        sb_init(&reasoning);
        char role[16] = "user";
        int ok = api_message(pool, m, role, sizeof(role), &content) == 0;
        api_role(role);
        int assistant = api_role_is(role, "assistant");
        int n_calls = ok && assistant ? api_assistant_tool_calls(pool, m, &calls) : 0;
        if (!ok || n_calls < 0 || content.oom || calls.oom) {
            int r = content.oom || calls.oom ? -4 : ok && n_calls < 0 ? -3 : -1;   // (before sb_free clears them)
            sb_free(&content);
            sb_free(&calls);
            sb_free(&reasoning);
            return r;
        }
        api_trim(&content);
        if (assistant) {   // its reasoning: the message's reasoning_content, else what its text holds before </think>
            int rc = json_get(pool, m, "reasoning_content");
            if (rc >= 0 && pool[rc].type == J_STR) {
                json_str_sb(pool, rc, &reasoning);
                api_trim(&reasoning);
                api_drop_think(&content, NULL);
            } else {
                api_drop_think(&content, &reasoning);
            }
            if (reasoning.oom) api_oom = 1;
        }
        if (i == query) *think_switch = api_think_switch(&content);
        if (in_results && !api_role_is(role, "tool")) {
            api_ids[n++] = IM_END;
            n = encode_into(api_ids, n, cap, "\n");
            in_results = 0;
        }
        if (api_role_is(role, "tool")) {
            if (!in_results) {
                api_ids[n++] = IM_START;
                n = encode_into(api_ids, n, cap, "user");
                in_results = 1;
            }
            n = encode_into(api_ids, n, cap, "\n");
            if (n < cap) api_ids[n++] = TOOL_RESP;
            n = encode_into(api_ids, n, cap, "\n");
            if (content.p) n = api_encode_text(api_ids, n, cap, content.p);
            n = encode_into(api_ids, n, cap, "\n");
            if (n < cap) api_ids[n++] = TOOL_RESP_END;
        } else {
            api_ids[n++] = IM_START;
            n = encode_into(api_ids, n, cap, role);
            n = encode_into(api_ids, n, cap, "\n");
            if (assistant && i > query && eng.qwen35) {   // (a turn after the question keeps its reasoning)
                if (n < cap) api_ids[n++] = THINK;
                n = encode_into(api_ids, n, cap, "\n");
                if (reasoning.p) n = encode_into(api_ids, n, cap, reasoning.p);
                n = encode_into(api_ids, n, cap, "\n");
                if (n < cap) api_ids[n++] = THINK_END;
                n = encode_into(api_ids, n, cap, "\n\n");
            }
            if (content.p) n = api_encode_text(api_ids, n, cap, content.p);
            if (n_calls) {
                if (content.n) n = encode_into(api_ids, n, cap, "\n\n");
                n = api_encode_text(api_ids, n, cap, calls.p);
            }
            if (n + 2 <= cap) {
                api_ids[n++] = IM_END;
                n = encode_into(api_ids, n, cap, "\n");
                if (!has_tools && i == 0 && api_role_is(role, "system")) api_sys_end = n;
            }
        }
        sb_free(&content);
        sb_free(&calls);
        sb_free(&reasoning);
        if (n + 2 > cap) return -2;   // the text filled what was left (it may have been cut): too long
    }
    if (in_results) {
        api_ids[n++] = IM_END;
        n = encode_into(api_ids, n, cap, "\n");
        *tool_turn = 1;
    }
    return n;
}

// The assistant's turn after the n ids of the messages: <think>\n to reason, or the empty thought block (as the chat
// does, enable_thinking=false), then the start of the call that tool_choice asks for (also in *forced). *head is
// where the turn's "assistant\n" ends (the state worth keeping, see the top of this file). Returns the number of ids.
static int api_turn(int n, int think, const ChatRequest* cr, Sb* forced, int* head) {
    api_ids[n++] = IM_START;
    n = encode_into(api_ids, n, API_IDS, "assistant\n");
    *head = n;
    if (eng.qwen35) {
        api_ids[n++] = THINK;
        if (think) return encode_into(api_ids, n, API_IDS, "\n");
        n = encode_into(api_ids, n, API_IDS, "\n\n");
        api_ids[n++] = THINK_END;
        n = encode_into(api_ids, n, API_IDS, "\n\n");
    }
    if (cr->n_tools > 0 && (cr->tool_choice == TOOL_REQUIRED || cr->tool_choice == TOOL_NAMED)) {
        sb_str(forced, "<tool_call>\n<function=");
        if (cr->tool_choice == TOOL_NAMED) {
            sb_str(forced, cr->tool_name);
            sb_str(forced, ">\n");
        }
        if (forced->p && !forced->oom) n = api_encode_text(api_ids, n, API_IDS, forced->p);
        else api_oom = 1;
    }
    return n;
}

// Whether the state after head positions can be kept
static int api_can_snap(int head) {
#ifdef GARLIC_27B
    return eng.qwen35 && engine_park_room(&eng, head, NULL);
#else
    (void)head;
    uint64_t need = engine_state_size(&eng);
    return eng.qwen35 && eng.asr.ws_end && eng.asr.ws_end - eng.asr.ws_begin >= need;
#endif
}

// Reads ids[from, to) of the prompt in pieces of API_CHUNK, the last one drawing next_token at temperature temp.
// Returns 0, 1 if the client left or Circle stopped it (between pieces), or -1 on an engine error.
static int api_read(int fd, int from, int to, float temp) {
    double t0 = now();
    for (int at = from; at < to; at += API_CHUNK) {
        if (at > from && (api_client_gone(fd) || api_chat_step(0))) return 1;
        int k = to - at < API_CHUNK ? to - at : API_CHUNK;
#ifdef GARLIC_27B
        unsigned sd = seed;   // (one seed for the whole prompt: api_job moves it on once it is read)
#else
        unsigned sd = seed++;
#endif
        if (engine_run(&eng, api_ids + at, k, at, temp, sd, &next_token)) return -1;
    }
    double s = now() - t0;
    if (to - from >= API_CHUNK && s > 0) api_tok_s = s / (to - from);   // (what a file saves: api_park_worth)
    return 0;
}

// ---- the copies in files -----------------------------------------------------------------------------------------
static void api_cost_add(ApiCost* c, double s) { c->s[c->n++ % API_COST_N] = s; }
static double api_cost(const ApiCost* c) {
    double least = c->n ? c->s[0] : API_PARK_FIRST;
    for (int i = 1; i < c->n && i < API_COST_N; i++)
        if (c->s[i] < least) least = c->s[i];
    return least;
}

typedef struct {
    int slot, n, how;
} ApiPark;

static int api_park_runs(void* user, int act, ConvRunFn run, void* arg) {
    const ApiPark* p = user;
    return engine_park_runs(&eng, p->slot, p->n, act ? p->how : ENGINE_PARK_COUNT, run, arg);
}

static void api_park_path(int slot, char* path, size_t size) {
    snprintf(path, size, "%s%c", API_PARK_PATH, slot ? 't' : 'q');
}

// The files of an earlier run of the app, this model's or the other's (main.c, at the start): never read again
static void api_park_clean(void) {
    char path[512];
    for (int slot = 0; slot < 4; slot++) {
        snprintf(path, sizeof(path), "%s%c", slot < 2 ? API_PARK_PATH : API_PARK_OTHER, slot & 1 ? 't' : 'q');
        unlink(path);
    }
}

// Whether a file that spares reading `tokens` of a prompt is worth writing: at least `least` of them, and their
// reading slower than writing the file and reading it back
static int api_park_worth(int tokens, int least) {
    if (!api_park_disk || !eng.qwen35 || tokens < least) return 0;
    double disk = api_cost(&api_park_save) + api_cost(&api_park_load);
    if (tokens * api_tok_s > disk) return 1;
    say("api: no copy on the disk: it spares %d tokens (%.1f s) and the disk takes %.1f s to keep and give it back",
        tokens, tokens * api_tok_s, disk);
    return 0;
}

// The state after n positions written to a file (slot 0: the question's copy, 1: a tip's): 0, or -1 (nothing kept)
static int api_park_out(int slot, int n) {
    ApiPark p = {slot, n, ENGINE_PARK_OUT};
    char path[512];
    api_park_path(slot, path, sizeof(path));
    uint64_t key = (uint64_t)time(NULL) << 24 | (++api_park_saves & 0xffffff), bytes = 0;
    int64_t room = API_PARK_FREE(path);
    static int room_said;
    if (room < 0 && !room_said)
        room_said = 1, say("api: the disk does not say how much room it has: the copies' files are written without "
                           "keeping %d MiB free (each is rewritten in its place; removed when the app starts)",
                           api_park_reserve);
    double t0 = now();
    int r = conv_blob_save(path, key, room, (uint64_t)api_park_reserve << 20, api_park_runs, &p, &bytes);
    double s = now() - t0;
    api_park_key[slot] = r ? 0 : key;
    if (r) {
        if (r > 0) say("api: no copy on the disk: %lld MiB free, %d must stay free", room >> 20, api_park_reserve);
        else say("api: the state after %d tokens could not be written to the disk", n);
        return -1;
    }
    api_cost_add(&api_park_save, s);
    say("api: the state after %d tokens (%s) kept on the disk: %.1f MiB in %.0f ms", n,
        slot ? "a tool call's turn" : "the question's", bytes / 1048576.0, s * 1000);
    return 0;
}

// A file's state (n positions) put back: 0, or -1 (then the engine's state is not to be used)
static int api_park_in(int slot, int n) {
    if (eng.park_out_n[slot] != n) return -1;   // (something wrote before it since: the engine dropped it)
    ApiPark p = {slot, n, ENGINE_PARK_IN};
    char path[512];
    api_park_path(slot, path, sizeof(path));
    uint64_t bytes = 0;
    double t0 = now();
    int r = conv_blob_load(path, api_park_key[slot], api_park_runs, &p, &bytes);
    double s = now() - t0;
    if (r) {
        say("api: the state kept on the disk %s", r == -2 ? "was not read back whole (a read failed or its checksum "
                                                             "differs)" : "is not there");
        return -1;
    }
    api_cost_add(&api_park_load, s);
    say("api: the state after %d tokens put back from the disk: %.1f MiB in %.0f ms", n, bytes / 1048576.0, s * 1000);
    return 0;
}

#ifndef GARLIC_27B
// The tip's copy: after the question's in the dictation's work memory, when both fit
static uint64_t api_tip_buf(void) { return eng.asr.ws_begin + ((engine_state_size(&eng) + 255) & ~255ull); }
static int api_can_tip(void) {
    return api_can_snap(0) && eng.asr.ws_end - eng.asr.ws_begin >= api_tip_buf() - eng.asr.ws_begin +
                                                                       engine_state_size(&eng);
}
#endif

// A copy put back into the engine (tip 1: the tip's, 0: the question's), if it still stands where it is: 0, or -1
static int api_copy_load(int tip) {
#ifdef GARLIC_27B
    int n = tip ? api_tip_n : api_snap_n;
    if ((tip ? api_t_where : api_q_where) == API_IN_FILE) return api_park_in(tip, n);
    return eng.park_n == n ? engine_park_load(&eng) : -1;   // (anything that wrote before it, or past the floor)
#else
    if (tip && api_t_where == API_IN_FILE) return api_park_in(1, api_tip_n);
    if (tip) return api_can_tip() ? engine_state_copy(&eng, api_tip_buf(), 0) : -1;
    return api_can_snap(0) ? engine_state_copy(&eng, eng.asr.ws_begin, 0) : -1;
#endif
}

// Where a new copy after head positions would go (-1: nowhere), a tip's or the question's; `tokens`: the reading it
// spares the next request (head less where this one began)
static int api_copy_place(int tip, int head, int tokens) {
#ifdef GARLIC_27B
    // (the park, unless it must keep the question's copy; else a file, when it is worth it)
    if (api_can_snap(head) && !(tip && api_q_where == API_IN_PARK)) return API_IN_PARK;
    return api_park_worth(tokens, tip ? API_PARK_STEP : API_PARK_ALONE) ? API_IN_FILE : -1;
#else
    // (the question's copy in the work memory only; the tip's there too when both fit, else in a file when worth it)
    if (!tip) return api_can_snap(head) ? API_IN_PARK : -1;
    if (api_can_tip()) return API_IN_PARK;
    return api_park_worth(tokens, API_PARK_STEP) ? API_IN_FILE : -1;
#endif
}

// The state after ids[0, head) saved for the next request: a tip's copy, or the question's (which drops the tip's)
static void api_copy_save(int tip, int head, int where) {
#ifdef GARLIC_27B
    int bad = where == API_IN_PARK ? engine_park_save(&eng, head) : api_park_out(tip, head);
#else
    int bad = where == API_IN_FILE ? api_park_out(1, head)
                                   : engine_state_copy(&eng, tip ? api_tip_buf() : eng.asr.ws_begin, 1);
#endif
    api_tip_n = 0;
    if (tip) {   // (its ids begin with the question's copy's, which the prompt began with)
        if (bad) return;
        memcpy(api_snap_ids + api_snap_n, api_ids + api_snap_n, (size_t)(head - api_snap_n) * sizeof(uint32_t));
        api_tip_n = head;
        api_t_where = where;
        return;
    }
    if (bad) {
        api_snap_n = 0;
        return;
    }
    memcpy(api_snap_ids, api_ids, (size_t)head * sizeof(uint32_t));
    api_snap_n = head;
#ifdef GARLIC_27B
    api_q_where = where;
#else
    api_conv_n = 0;   // (a new copy: not on the disk yet)
#endif
}

#ifndef GARLIC_27B
// Whether the state after at positions, the end of the instructions, can have the second place
static int api_can_pin(int at) { return eng.qwen35 && eng.pin_cap && at >= API_PIN_MIN; }

// The second state put back, if the prompt begins with the ids it stands for (and they end before head)
static int api_pin_use(int head) {
    if (api_pin_n > 0 && eng.pin_n != api_pin_n) api_pin_n = 0;   // (something wrote before it: the engine dropped it)
    if (api_pin_n <= 0 || api_pin_n >= head) return 0;
    if (memcmp(api_ids, api_pin_ids, (size_t)api_pin_n * sizeof(uint32_t))) return 0;
    if (engine_pin_load(&eng)) {
        api_pin_n = 0;
        return 0;
    }
    return 1;
}

// The state after ids[0, at) saved in the second place
static void api_pin_save(int at) {
    api_pin_n = 0;
    if (engine_pin_save(&eng, at)) return;
    memcpy(api_pin_ids, api_ids, (size_t)at * sizeof(uint32_t));
    api_pin_n = at;
    say("api: the state after the instructions (%d tokens) kept apart for other conversations", at);
}

// How far the second state would take this prompt (0: it would not be used)
static int api_pin_at(int head) {
    if (api_pin_n <= 0 || eng.pin_n != api_pin_n || api_pin_n >= head) return 0;
    return memcmp(api_ids, api_pin_ids, (size_t)api_pin_n * sizeof(uint32_t)) ? 0 : api_pin_n;
}

// ---- the conversation on the disk -----------------------------------------------------------------------------------
// Whether conversations are kept on the disk; the first call opens the store (files of another model, cache or
// version of the app are removed then)
static int api_conv_open(void) {
    if (api_conv_state) return api_conv_state > 0;
    if (!engine_conv_pos_bytes(&eng) || api_conv_slots <= 0) {
        api_conv_state = -1;
        return 0;
    }
    if (!api_can_snap(0)) return 0;   // (no place for the state now: asked again at the next request)
    ConvSig sig;
    engine_conv_sig(&eng, app_version(), &sig);
    if (!sig.per_pos) {   // (the weights file could not be read to tell these weights from others)
        api_conv_state = -1;
        say("api: no conversation is kept on the disk: the weights file could not be read for its hash");
        return 0;
    }
    conv_open(&api_conv, API_CONV_PREFIX, api_conv_slots, (uint64_t)api_conv_quota << 20,
              (uint64_t)api_conv_reserve << 20, &sig);
    api_conv_state = 1;
    long long room = conv_free(&api_conv);
    say("api: conversations kept on the disk: %d at most, %d MiB in all; %u MiB there now%s; %lld MiB free on the "
        "disk, %d must stay free; weights %016llx", api_conv.slots, api_conv_quota,
        (unsigned)(conv_bytes(&api_conv) >> 20),
        api_conv.removed ? "; files of another model or version, or cut short, were removed" : "",
        room < 0 ? -1 : room >> 20, api_conv_reserve, (unsigned long long)sig.weights_hash);
    return 1;
}

// The state size the files were opened with is the engine's now (the MTP head's carry is part of it: while the head
// is away nothing is kept or read)
static int api_conv_fits(void) { return api_can_snap(0) && engine_state_size(&eng) == api_conv.sig.state_bytes; }

// A conversation kept on the disk that the prompt (n ids) begins with, ending past `beyond` and not past head: its
// cache and state read back, and the first copy made of it. Returns its positions, or 0 (nothing read, or a file that
// does not read whole: the caller starts from nothing).
static int api_conv_use(int n, int head, int beyond) {
    uint32_t at;
    if (!api_conv_open() || !api_conv_fits()) return 0;
    int slot = conv_find(&api_conv, api_ids, (uint32_t)n, (uint32_t)head, &at);
    if (slot < 0 || (int)at <= beyond || (int)at < api_conv_min) return 0;
    double t0 = now();
    int bad = conv_load(&api_conv, slot, (void*)(uintptr_t)eng.asr.ws_begin, engine_conv_runs, &eng);
    engine_conv_loaded(&eng, (int)at);   // (also when it stopped half way: those positions were written)
    if (!bad) bad = engine_state_copy(&eng, eng.asr.ws_begin, 0);
    if (bad) {
        say("api: %s", api_conv.note[0] ? api_conv.note : "the conversation kept on the disk could not be put back");
        return 0;
    }
    memcpy(api_snap_ids, api_ids, (size_t)at * sizeof(uint32_t));
    api_snap_n = api_conv_n = (int)at;
    api_tip_n = 0;
    say("api: a conversation kept on the disk put back (%u tokens): %.1f MiB in %.0f ms", at,
        ((double)at * api_conv.sig.per_pos + api_conv.sig.state_bytes) / 1048576.0, (now() - t0) * 1000);
    return (int)at;
}

// After a request is answered (main.c): the question's copy, when it is a new one and long enough, goes to the disk
// with the cache of its positions. Nothing has run the model since the reply, so both are still the request's. (A
// tip's copy stays in memory only: the run's next request uses it there.)
static void api_conv_keep(void) {
    if (api_snap_n < api_conv_min || api_snap_n == api_conv_n || !api_conv_open() || !api_conv_fits())
        return;
    double t0 = now();
    ConvSlot was[CONV_SLOTS_MAX];   // (what the slot written held: a turn more of its conversation only adds)
    memcpy(was, api_conv.slot, sizeof(was));
    int r = conv_save(&api_conv, api_snap_ids, (uint32_t)api_snap_n, (const void*)(uintptr_t)eng.asr.ws_begin,
                      engine_conv_runs, &eng);
    api_conv_n = api_snap_n;   // (kept or not: not tried again for the same copy)
    if (r == 0) {
        const ConvSlot *t = &api_conv.slot[api_conv.order[0]], *o = &was[api_conv.order[0]];
        uint64_t put = t->bytes - (o->used && o->nonce == t->nonce && o->bytes <= t->bytes ? o->bytes : 0);
        say("api: the conversation (%d tokens) kept on the disk: %.1f MiB written in %.0f ms; %u MiB there now",
            api_snap_n, put / 1048576.0, (now() - t0) * 1000, (unsigned)(conv_bytes(&api_conv) >> 20));
    } else if (r < 0)
        say("api: %s", api_conv.note[0] ? api_conv.note : "the conversation could not be kept on the disk");
}
#endif

// Reads the prompt (n ids), starting from the copy it begins with that reaches furthest. Returns as api_read.
static int api_read_prompt(int fd, int n, int head, int tool_turn, float temp, int* cached) {
    int top = api_snap_n > 0 && api_tip_n > api_snap_n ? api_tip_n : api_snap_n, same = 0;
    while (same < top && same < head && api_ids[same] == api_snap_ids[same]) same++;
    *cached = 0;
    int hit = 1, from_q = 0;   // (hit: the prompt began with a copy, the tip's, the question's or one on the disk)
    if (top > api_snap_n && same == api_tip_n && api_copy_load(1) == 0) {
        *cached = api_tip_n;
    } else if (api_tip_n = 0, api_snap_n > 0 && same >= api_snap_n && api_copy_load(0) == 0) {
        // (the tip's copy is dropped whatever comes next: reading writes the positions it stands for)
        *cached = api_snap_n;
        from_q = 1;
#ifndef GARLIC_27B
    } else if ((*cached = api_conv_use(n, head, api_pin_at(head))) > 0) {
        // (kept on the disk, further than the second state reaches: it is the question's copy now)
    } else if (api_pin_use(head)) {   // (another conversation with the same instructions)
        api_snap_n = 0;
        *cached = api_pin_n;
        hit = 0;
#endif
    } else {
        api_snap_n = 0;
        hit = 0;
        engine_reset(&eng);
    }
    int from = *cached;
#ifndef GARLIC_27B
    if (api_sys_end > from && api_sys_end < head && api_can_pin(api_sys_end)) {   // (reading passes their end)
        int r = api_read(fd, from, api_sys_end, temp);
        if (r) return r;
        api_pin_save(api_sys_end);
        from = api_sys_end;
    }
#endif
    // A new state to keep, up to this turn's assistant: the question's copy where the turn is not a tool call's or the
    // prompt began with no copy (as before 1.23); else the tip's, so that the run's next request reads only this turn
    // and the results after it, while a new question, or a step the client changed, still reads from the question's.
    int tip = tool_turn && hit, where = -1;
    if (head > from && head < n) {
#ifdef GARLIC_27B
        // (a run's first tip takes the park: the question's copy, there now and just put back, goes to a file first)
        if (tip && from_q && api_q_where == API_IN_PARK && api_can_snap(head) &&
            api_park_worth(api_snap_n, API_PARK_STEP) && api_park_out(0, api_snap_n) == 0)
            api_q_where = API_IN_FILE;
#else
        (void)from_q;
#endif
        where = api_copy_place(tip, head, tip ? head - api_snap_n : head);
    }
    int r = api_read(fd, from, where >= 0 ? head : n, temp);
    if (r || where < 0) return r;
    api_copy_save(tip, head, where);
    return api_read(fd, head, n, temp);
}

// After an engine error: neither kept state is trusted
static void api_keep_none(void) {
    api_snap_n = api_tip_n = 0;
#ifndef GARLIC_27B
    api_pin_n = 0;
    engine_pin_drop(&eng);
    api_conv_n = 0;
#endif
}

static void api_error(int fd, const char* status_line, const char* message, const char* type, const char* code) {
    Sb s;
    sb_init(&s);
    api_json_error(&s, message, type, code);
    Sb h;
    sb_init(&h);
    sb_str(&h, status_line);
    sb_str(&h, "\r\nContent-Type: application/json\r\nContent-Length: ");
    sb_int(&h, (long long)s.n);
    sb_str(&h, "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
    if (h.p && s.p && api_send(fd, h.p, h.n) == 0) api_send(fd, s.p, s.n);
    sb_free(&h);
    sb_free(&s);
}

// The tokens of the tool block alone (api_system_tools without the request's own system text), written into
// api_ids: only for the answer to a request that is refused (its prompt is not needed any more). -1 if it fills them.
static int api_tools_tokens(const JNode* pool, const ChatRequest* cr) {
    Sb sys;
    sb_init(&sys);
    api_system_tools(pool, cr, "", &sys);
    int n = sys.p && !sys.oom ? api_encode_text(api_ids, 0, API_IDS, sys.p) : -1;
    sb_free(&sys);
    return n >= API_IDS ? -1 : n;
}

// The answer to a request that does not fit the context window, worded as OpenAI's (clients read the numbers in it):
// prompt is the messages' tokens (-1: more than API_IDS - API_TAIL), completion the max_tokens asked for (0: none).
// It never says "tool" or "function": some clients take a 400 that does to mean that the server cannot call tools,
// and stop sending them. The tools are "the schemas sent with the request".
static void api_too_long(int fd, const JNode* pool, const ChatRequest* cr, int prompt, int completion) {
    char msg[512];
    int window = (int)eng.ctx_limit, k;
    if (prompt < 0)
        k = snprintf(msg, sizeof(msg), "This model's maximum context length is %d tokens. However, your messages take "
                     "more than %d tokens.", window, API_IDS - API_TAIL);
    else if (!completion)
        k = snprintf(msg, sizeof(msg), "This model's maximum context length is %d tokens. However, your messages take "
                     "%d tokens.", window, prompt);
    else
        k = snprintf(msg, sizeof(msg), "This model's maximum context length is %d tokens. However, you requested %d "
                     "tokens (%d in the messages, %d in the completion).", window, prompt + completion, prompt,
                     completion);
    if (cr->n_tools > 0 && cr->tool_choice != TOOL_NONE && k > 0 && k < (int)sizeof(msg)) {
        int t = api_tools_tokens(pool, cr);
        char what[48];
        if (cr->n_tools == 1) snprintf(what, sizeof(what), "The schema sent with the request takes");
        else snprintf(what, sizeof(what), "The %d schemas sent with the request take", cr->n_tools);
        if (t < 0) k += snprintf(msg + k, sizeof(msg) - k, " %s more than %d of them.", what, API_IDS - 1);
        else k += snprintf(msg + k, sizeof(msg) - k, " %s %d of them.", what, t);
    }
    if (k > 0 && k < (int)sizeof(msg))
        snprintf(msg + k, sizeof(msg) - k, completion ? " Please reduce the length of the messages or completion."
                                                      : " Please reduce the length of the messages.");
    say("api: request refused: %s", msg);
    api_error(fd, "HTTP/1.1 400 Bad Request", msg, "invalid_request_error", "context_length_exceeded");
}

#ifdef GARLIC_27B
// Whether the end of a prompt (its last 1024 tokens, read back as text) has code in it (code_mode.h)
static int api_code_prompt(int n) {
    static char buf[16384];
    int len = 0;
    for (int i = n > 1024 ? n - 1024 : 0; i < n; i++) {
        const uint8_t* b;
        int nb = tok_piece(&tok, api_ids[i], &b);
        if (nb > 0 && len + nb < (int)sizeof(buf) - 1) memcpy(buf + len, b, (size_t)nb), len += nb;
    }
    buf[len] = 0;
    return code_signals(buf);
}
#endif

static int api_is_blank(const uint8_t* p, int n) {
    for (int i = 0; i < n; i++)
        if (p[i] != '\n' && p[i] != '\r' && p[i] != ' ') return 0;
    return 1;
}

static void api_job(ApiJob* job) {
    static unsigned api_count;
    if (api_client_gone(job->fd)) {   // (it waited in line, and its client has given up meanwhile)
        say("api: the client of a waiting request left; nothing to answer");
        return;
    }
    ChatRequest cr;
    const char* err = NULL;
    JNode* pool = api_chat_parse_pool(job->body, job->body_len, &cr, &err);
    if (!pool && !err) {   // (no memory: the modal screens' copies go, 8 MB each, and it is read once more)
        ui_free_caches();
        pool = api_chat_parse_pool(job->body, job->body_len, &cr, &err);
    }
    if (!pool) {
        say("api: request refused: %s", err ? err : "out of memory");
        if (err) api_error(job->fd, "HTTP/1.1 400 Bad Request", err, "invalid_request_error", "invalid_body");
        else api_error(job->fd, "HTTP/1.1 500 Internal Server Error", "Out of memory.", "server_error", NULL);
        return;
    }
    int think_switch, tool_turn;
    api_oom = 0;
    int n = api_prompt(pool, &cr, &think_switch, &tool_turn);
    if (n == -4 || api_oom) {
        free(pool);
        say("api: request refused: out of memory while writing its prompt");
        api_error(job->fd, "HTTP/1.1 500 Internal Server Error", "Out of memory.", "server_error", NULL);
        return;
    }
    if (n == -1 || n == -3) {
        free(pool);
        const char* why = n == -1 ? "A message is malformed: it needs a 'role', and 'content' must be a string or an "
                                    "array of parts."
                                  : "An assistant message's 'tool_calls' are malformed: each needs a function with a "
                                    "'name'.";
        say("api: request refused: %s", why);
        api_error(job->fd, "HTTP/1.1 400 Bad Request", why, "invalid_request_error", "invalid_body");
        return;
    }
    if (n < 0) {
        api_too_long(job->fd, pool, &cr, -1, cr.max_tokens);
        free(pool);
        return;
    }
    int has_tools = cr.n_tools > 0 && cr.tool_choice != TOOL_NONE;
    int forced_call = has_tools && (cr.tool_choice == TOOL_REQUIRED || cr.tool_choice == TOOL_NAMED);
#ifdef GARLIC_27B
    if (eng.packs && engine_lm_pack(&eng, has_tools || api_code_prompt(n))) {   // (lm_head's code pack: main.c)
        api_error(job->fd, "HTTP/1.1 500 Internal Server Error", eng.error, "server_error", NULL);
        free(pool);
        return;
    }
#endif
    int auto_max = !cr.max_tokens;   // no max_tokens: the answer may use the rest of the context window
    // Reasoning, when asked for and when the context has room for it besides the answer and the closing sentence
    // (not when tool_choice makes the reply begin with a call).
    int want = think_switch >= 0 ? think_switch : cr.think >= 0 ? cr.think : think_on;
    int think_budget = 0;
    if (want && eng.qwen35 && !forced_call) {
        think_budget = (int)eng.ctx_limit - (n + API_TAIL) - (auto_max ? API_ANSWER_MIN : cr.max_tokens) - 64;
        if (think_budget > think_cap) think_budget = think_cap;
        if (think_budget < API_THINK_MIN) think_budget = 0;
    }
    int think = think_budget > 0, head;
    Sb text;   // the reply (all of it), beginning with the call tool_choice asked for
    sb_init(&text);
    n = api_turn(n, think, &cr, &text, &head);
    if (api_oom) {
        sb_free(&text);
        free(pool);
        say("api: request refused: out of memory while writing its prompt");
        api_error(job->fd, "HTTP/1.1 500 Internal Server Error", "Out of memory.", "server_error", NULL);
        return;
    }
    if (auto_max) cr.max_tokens = (int)eng.ctx_limit - n - 2 - (think ? think_budget + 64 : 0);
    if (cr.max_tokens < 1 || n + cr.max_tokens + 2 > (int)eng.ctx_limit) {
        sb_free(&text);
        api_too_long(job->fd, pool, &cr, n, auto_max ? 0 : cr.max_tokens);
        free(pool);
        return;
    }
    free(pool);   // (the prompt is written: the request's pool is not needed while the model answers)
    pool = NULL;
    // the model answers this request: the conversation on screen starts again from nothing (a request refused
    // above leaves it as it was)
    pos = 0;
    need_close = 0;
    hist_n = hist_done = 0;
    thinking = think_turn = 0;
    sys_pre = 0;
    view.scroll = 0;
    api_chat_begin();   // (clears the conversation: a note says that a request is being answered)
    if (cr.has_seed) seed = cr.seed;
    char id[48];   // (the time in it: ids of the tool calls stay unique when the app starts again)
    snprintf(id, sizeof(id), "chatcmpl-%llx%u", (unsigned long long)time(NULL), ++api_count);
    const char* model = api_model();
    long long created = (long long)time(NULL);
    int fd = job->fd, cached = 0;
    double tp = now();
    int read = api_read_prompt(fd, n, head, tool_turn, think ? THINK_T : (float)cr.temperature, &cached);
#ifdef GARLIC_27B
    seed++;   // (the prompt's seed, api_read)
    if (read == 0 && !api_snap_n && eng.qwen35 && !api_park_disk) {
        uint32_t reach;
        engine_park_room(&eng, 1, &reach);
        if (reach && head > (int)reach)
            say("api: nothing kept for the next request: the prompt passes position %u, where the copy goes", reach);
    }
#endif
    say("api: prompt of %d tokens (%d kept from the last request) in %.2f s, up to %d new, T %.2f%s%s%s", n, cached,
        now() - tp, cr.max_tokens, cr.temperature, think ? ", reasoning" : "", has_tools ? ", tools" : "",
        cr.stream ? ", streamed" : "");
    if (read < 0) {
        api_keep_none();
        sb_free(&text);
        api_error(fd, "HTTP/1.1 500 Internal Server Error", eng.error, "server_error", NULL);
        pos = 0;
        api_chat_end();
        return;
    }
    if (read > 0 && api_client_gone(fd)) {   // (no one to answer)
        sb_free(&text);
        pos = 0;
        api_chat_end();
        return;
    }
    pos = n;

    int streamed = 0, client_gone = 0, error = 0;
    if (cr.stream) {
        const char* h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                        "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        if (api_send(fd, h, strlen(h))) client_gone = 1;
        streamed = 1;
        Sb first;
        sb_init(&first);
        api_json_chunk(&first, id, model, created, "assistant", "", 0, "", 0, NULL);
        if (!client_gone && first.p && api_send_event(fd, first.p)) client_gone = 1;
        sb_free(&first);
    }

    // What is still to be sent of the answer, and the reasoning before it (all of it, and what is still to be sent):
    // bytes of the last tokens that are not yet a whole character, or (pend) that may begin a <tool_call>.
    Sb pend, rtext, rpend;
    sb_init(&pend);
    sb_init(&rtext);
    sb_init(&rpend);
    int in_call = text.n > 0;   // the reply is inside a tool call: its text is not streamed
    api_lp_begin(&cr, &text);
    int produced = 0, think_n = 0, stopped = read > 0, cut = 0, in_think = think, next_look = API_LOOK;
    const char* finish = "length";
    // The tokens to write: the one a step drew, after those it kept from the MTP head's draft (the model has read
    // these already). Without the head a step is one token.
    uint32_t q[9];
    int nq = 1, iq = 0;
    q[0] = next_token;
    double t0 = now();
    api_chat_reply();
    while (!stopped && produced < cr.max_tokens) {
        uint32_t t = q[iq++];
        const uint8_t* bytes = NULL;
        if (in_think) {
            int natural = t == THINK_END;
            if (natural || t == IM_END || t == eng.eos2 || t == eng.eos || think_n >= think_budget) {
                in_think = 0;   // the answer begins (the bytes of a cut character are left out of the reasoning)
                rpend.n = 0;
                // without max_tokens the answer has the rest of the context: what the reasoning did not use too
                // (it begins after </think> or the closing sentence; 8 to spare for the blank line after them)
                if (auto_max) cr.max_tokens = (int)eng.ctx_limit - pos - (natural ? 1 : 64) - 8;
                if (!natural) {
                    // Qwen's closing sentence, </think> and the blank line; the answer is drawn after them
                    uint32_t ids[64];
                    int k = encode_into(ids, 0, 56, THINK_CLOSE);
                    ids[k++] = THINK_END;
                    k = encode_into(ids, k, 64, "\n\n");
                    cut = 1;
                    if (engine_run(&eng, ids, k, pos, (float)cr.temperature, seed++, &next_token)) {
                        error = 1;
                        break;
                    }
                    pos += k;
                    q[0] = next_token;
                    nq = 1, iq = 0;
                    continue;
                }
                // (</think> as the model wrote it goes in below like any token, and the answer is drawn after it)
            } else {
                int nb = tok_piece(&tok, t, &bytes);
                think_n++;
                if (nb > 0) {
                    sb_add(&rtext, (const char*)bytes, nb);
                    sb_add(&rpend, (const char*)bytes, nb);
                }
                if (streamed && api_stream_piece(fd, id, model, created, &rpend, rpend.n, 1)) client_gone = 1;
            }
        } else {
            if (t == IM_END || t == eng.eos2 || t == eng.eos) {
                finish = "stop";
                break;
            }
            int nb;
            if (has_tools && (t == TOOL_CALL || t == TOOL_CALL_END)) {   // (special tokens: their text, to be read)
                bytes = (const uint8_t*)(t == TOOL_CALL ? "<tool_call>" : "</tool_call>");
                nb = t == TOOL_CALL ? 11 : 12;
            } else {
                nb = tok_piece(&tok, t, &bytes);
            }
            // (after reasoning the answer begins with a blank line: not part of it, and not counted)
            int lead = think && !text.n && nb > 0 && api_is_blank(bytes, nb);
            if (!lead) produced++;
            if (nb > 0 && !lead) {
                size_t at = text.n;
                sb_add(&text, (const char*)bytes, nb);
                if (!in_call) sb_add(&pend, (const char*)bytes, nb);
                api_lp_note(t, iq - 1, at, text.n, in_call);   // (its row: the step's iq-1th)
            }
#ifdef GARLIC_27B
            if (eng.packs && !eng.pack_cur && text.p && strstr(text.p, "```") && engine_lm_pack(&eng, 1)) {
                error = 1;   // (the reply opened a ``` block: the code pack, once)
                break;
            }
#endif
            if (has_tools && !in_call && pend.n) {
                const char* call = strstr(pend.p, "<tool_call>");
                if (call) {   // the text before the call goes out (without the blank line); the call is read at the end
                    size_t before_call = api_trim_end(pend.p, (size_t)(call - pend.p));
                    api_lp.at_call = 1;
                    if (streamed && api_stream_piece(fd, id, model, created, &pend, before_call, 0)) client_gone = 1;
                    api_lp.at_call = 0;
                    pend.n = 0;
                    api_lp.base = text.n;
                    in_call = 1;
                }
            }
            if (streamed && !in_call && pend.n) {
                // with tools, spaces and line breaks at the end wait for what comes next: before a call they are left
                // out, as from the content of a whole reply
                size_t safe = has_tools ? api_trim_end(pend.p, api_tool_prefix(pend.p, pend.n)) : pend.n;
                if (api_stream_piece(fd, id, model, created, &pend, safe, 0)) client_gone = 1;
            }
            if (produced == cr.max_tokens) break;
        }
        if (client_gone) break;
        // a reply that is not streamed (or a tool call, whose text is not) sends nothing until it ends: a client that
        // has closed its connection meanwhile is seen by a look at it now and then
        if ((!streamed || in_call) && produced + think_n >= next_look) {
            next_look = produced + think_n + API_LOOK;
            if (api_client_gone(fd)) {
                client_gone = 1;
                break;
            }
        }
        if (iq < nq) continue;   // (the next token is one the last step kept)
        if (api_chat_step(produced + think_n)) {   // Circle: the reply ends here, cut short as by max_tokens
            stopped = 1;
            break;
        }
        float temp = in_think ? THINK_T : (float)cr.temperature;
        int ne = 0;   // tokens of the draft this step keeps
#ifdef GARLIC_SPEC
        if (spec_active(&eng)) {
            int left = in_think ? think_budget - think_n : cr.max_tokens - produced;   // (a step never keeps more)
            if (engine_spec_step(&eng, t, pos, temp, seed++, left > 0 ? left + 1 : 1, q, &ne, &next_token)) {
                error = 1;
                break;
            }
#ifdef GARLIC_27B
            seed += (unsigned)ne;   // (every token with the seed it would have one at a time: engine_spec27.inc)
#endif
        } else
#endif
        if (engine_run(&eng, &t, 1, pos, temp, seed++, &next_token)) {
            error = 1;
            break;
        }
        pos += 1 + ne;
        q[ne] = next_token;
        nq = ne + 1, iq = 0;
    }
    api_lp_engine_end();   // (every way out of the loop: no more tokens, so no more logprobs)
    if (error) api_keep_none();   // (the state may be half written)

    // The calls the reply ended with (only when the model ended it: a call cut short is not one), and the text
    // before them.
    ApiToolCall calls[API_MAX_TOOL_CALLS];
    Sb before;
    sb_init(&before);
    int n_calls = 0;
    if (has_tools && !strcmp(finish, "stop") && text.p && strstr(text.p, "<tool_call>")) {
        // the tools' schemas say which arguments are not strings (without them, out of memory: all are text)
        ChatRequest again;
        pool = api_chat_parse_pool(job->body, job->body_len, &again, &err);
        n_calls = api_parse_tool_calls(pool, pool ? &again : NULL, text.p, text.n, &before, calls,
                                       cr.parallel_tool_calls ? API_MAX_TOOL_CALLS : 1);
        free(pool);
        for (int i = 0; i < n_calls; i++) snprintf(calls[i].id, sizeof(calls[i].id), "call_%s_%d", id + 9, i + 1);
    }
    if (n_calls > 0) finish = "tool_calls";
    double dt = now() - t0;
    if (think)
        say("api: reasoning %d tokens%s", think_n, cut ? " (cut: closing sentence fed)" : in_think ? " (unfinished)" : "");
    say("api: %d tokens in %.1f s (%.1f tokens/s), %d tool calls, %s", produced + think_n, dt,
        dt > 0 ? (produced + think_n) / dt : 0.0, n_calls,
        error ? "engine error" : client_gone ? "the client left" : stopped ? "stopped" : finish);

    if (streamed) {
        if (!client_gone && !error) {
            // what was held back: text that looked like the start of a call (or a call that could not be read)
            if (!n_calls && in_call && text.p) {
                const char* call = strstr(text.p, "<tool_call>");
                size_t from = call ? (size_t)(call - text.p) : text.n;
                sb_add(&pend, text.p + from, text.n - from);
                api_lp.base = from;
            }
            if (!n_calls && api_stream_piece(fd, id, model, created, &pend, pend.n, 0)) client_gone = 1;
            for (int i = 0; i < n_calls && !client_gone; i++) {
                Sb ev;
                sb_init(&ev);
                api_json_chunk_tool(&ev, id, model, created, i, &calls[i]);
                if (ev.p && api_send_event(fd, ev.p)) client_gone = 1;
                sb_free(&ev);
            }
            Sb last;
            sb_init(&last);
            api_json_chunk(&last, id, model, created, NULL, "", 0, "", 0, finish);
            if (!client_gone && last.p && api_send_event(fd, last.p)) client_gone = 1;
            sb_free(&last);
            if (!client_gone && cr.include_usage) {   // (stream_options.include_usage: the usage, before [DONE])
                Sb u;
                sb_init(&u);
                api_json_chunk_usage(&u, id, model, created, n, cached, produced + think_n, think_n);
                if (u.p && api_send_event(fd, u.p)) client_gone = 1;
                sb_free(&u);
            }
            if (!client_gone) api_send(fd, "data: [DONE]\n\n", 14);
        }
        if (error && !client_gone) {   // the headers are out: the error goes in the stream
            Sb e;
            sb_init(&e);
            api_json_error(&e, eng.error, "server_error", NULL);
            if (e.p) api_send_event(fd, e.p);
            sb_free(&e);
        }
    } else if (client_gone) {
        // (no one to answer)
    } else if (error) {
        api_error(fd, "HTTP/1.1 500 Internal Server Error", eng.error, "server_error", NULL);
    } else {
        Sb body, head_s;
        sb_init(&body);
        sb_init(&head_s);
        // a reply cut short (max_tokens, Circle) may end inside a character: those bytes are left out, as in a stream,
        // so the JSON stays valid UTF-8; the reasoning's last line break goes too
        const Sb* answer = n_calls ? &before : &text;
        size_t tn = answer->p ? api_utf8_whole((const uint8_t*)answer->p, answer->n) : 0;
        size_t rn = rtext.p ? api_utf8_whole((const uint8_t*)rtext.p, rtext.n) : 0;
        while (rn && (rtext.p[rn - 1] == '\n' || rtext.p[rn - 1] == ' ')) rn--;
        // logprobs: those of the tokens of the content (with calls, of the text before the first, as `before` is)
        Sb lp;
        sb_init(&lp);
        if (api_lp.on && !api_lp.failed) {
            const char* call = n_calls && text.p ? strstr(text.p, "<tool_call>") : NULL;
            api_lp_json(&lp, 0, call && (size_t)(call - text.p) < tn ? (size_t)(call - text.p) : tn, n_calls > 0);
        }
        int lp_mode = !api_lp.on ? 0 : api_lp.failed || lp.oom ? 2 : 1;
        api_json_completion_lp(&body, id, model, created, rtext.p ? rtext.p : "", rn, answer->p ? answer->p : "", tn,
                               calls, n_calls, finish, n, cached, produced + think_n, think_n, lp_mode,
                               lp.p ? lp.p : "", lp_mode == 1 ? lp.n : 0);
        if (body.oom && lp_mode == 1) {   // (out of memory with them: the reply without them)
            sb_free(&body);
            sb_init(&body);
            api_json_completion_lp(&body, id, model, created, rtext.p ? rtext.p : "", rn, answer->p ? answer->p : "",
                                   tn, calls, n_calls, finish, n, cached, produced + think_n, think_n, 2, "", 0);
        }
        sb_free(&lp);
        sb_str(&head_s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ");
        sb_int(&head_s, (long long)body.n);
        sb_str(&head_s, "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        if (body.oom || head_s.oom || !body.p || !head_s.p)   // (never a cut JSON with 200)
            api_error(fd, "HTTP/1.1 500 Internal Server Error", "Out of memory.", "server_error", NULL);
        else if (api_send(fd, head_s.p, head_s.n) == 0)
            api_send(fd, body.p, body.n);
        sb_free(&body);
        sb_free(&head_s);
    }
    api_free_tool_calls(calls, n_calls);
    api_lp_report();
    api_lp_free();
    sb_free(&before);
    sb_free(&text);
    sb_free(&pend);
    sb_free(&rtext);
    sb_free(&rpend);
#ifdef GARLIC_27B
    // (the reply wrote where a copy in the park was: past its floor)
    if (api_snap_n && api_tip_n > api_snap_n && api_t_where == API_IN_PARK && eng.park_n != api_tip_n) {
        say("api: the reply reached position %u, where the copy at the tool call's turn was: not kept", eng.park_floor);
        api_tip_n = 0;
    }
    if (api_snap_n && api_q_where == API_IN_PARK && eng.park_n != api_snap_n && api_tip_n <= api_snap_n) {
        say("api: the reply reached position %u, where the copy for the next request was: nothing kept", eng.park_floor);
        api_snap_n = 0;
    }
#endif
    // the engine's state is this request's; the conversation on screen starts again at position 0
    pos = 0;
    need_close = 0;
    api_chat_end();
}
