// SPDX-License-Identifier: GPL-3.0-or-later
// Everything the dashboard can show, collected about ten times a second by the screen thread.
#pragma once
#include <string>
#include <vector>
struct Dash {
    double now = 0;               // seconds since the app started
    std::string build, version;   // "c10-dash1", "0.9.0"
    std::string address;          // "192.168.1.20:11434"
    std::string clock;            // "23:41", empty when unknown
    std::string model;            // loaded model, empty when none
    int phase = 0;                // 0 idle, 1 reading the prompt, 2 thinking, 3 writing the answer
    double phase_s = 0;           // seconds in this phase
    double request_s = 0;         // seconds since the request started
    int prompt = 0, cached = 0;   // tokens of the prompt; how many of them were already known
    int read = 0;                 // prompt tokens read so far, the known ones included
    int written = 0, thought = 0; // tokens written so far (thinking included); thinking tokens
    double speed = 0;             // tokens per second now (reading or writing); 0 = unknown
    int context = 0;              // tokens the context can hold
    int context_used = 0;         // tokens in it now
    int loops = 0;                // Dory only: passes through its middle block, 0 = other model
    double gpu_mib = 0, gpu_total_mib = 0;     // graphics memory held by the engine, and the pool
    double free_ram_mib = 0;      // free normal memory, 0 = unknown
    int soc_c = 0, cpu_c = 0;     // temperatures, 0 = unknown
    int active = 0, queued = 0;   // requests
    unsigned long long requests = 0, errors = 0, tokens_in = 0, tokens_out = 0;   // since the app started
    std::string agent;            // who is asking, may be empty
    std::string problem;          // a real error to show, empty = none
    std::vector<float> speeds;    // speed once a second, oldest first, at most 120 values; 0 = nothing running
    std::vector<std::string> log; // newest last, at most 8 lines
};
