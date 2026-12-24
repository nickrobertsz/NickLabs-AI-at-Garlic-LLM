#!/usr/bin/env bash
# All host-side verification for NickLabs AI on Garlic LLM (no console contact). Usage: native-app/tools/test.sh
set -euo pipefail
A="$(cd "$(dirname "$0")/.." && pwd)"; R="$(dirname "$A")"
W="${NLAG_BUILD_ROOT:-$W}"; export NLAG_BUILD_ROOT="$W"; C8="${NLAG_C08_BUILD:-$(dirname "$W")/campaigns/08/build}"   # the worker folder (json.hpp, OpenSSL, 9B bundle) and the old long-context kernels
cd "$A"
INC=(-Isrc "-I$W/vendor")
echo "== build host server (ASan+UBSan / TSan)"
clang++ -std=c++17 -O1 -g -fsanitize=address,undefined -Wall -Wextra "${INC[@]}" src/host_main.cpp -o /tmp/native-host -pthread
clang++ -std=c++17 -O1 -g -fsanitize=thread -Wall "${INC[@]}" src/host_main.cpp -o /tmp/native-host-tsan -pthread
ST="$W/tests/sdk_stubs"; python3 tools/prepare_engine.py >/dev/null; python3 "$R/tools/c08/c08_overlay.py" "$A/build/engine" >/dev/null
echo "== unit helpers (utf8 reassembly, stop/tool gate)"
clang++ -std=c++17 -O1 -g -fsanitize=address,undefined -Wall -Wextra "${INC[@]}" tests/unit_helpers.cpp -o /tmp/unit_helpers -pthread && /tmp/unit_helpers
echo "== unit auth (ct_equal, parse_bearer)"
clang++ -std=c++17 -O1 -g -fsanitize=address,undefined -Wall -Wextra "${INC[@]}" tests/unit_auth.cpp -o /tmp/unit_auth && /tmp/unit_auth
echo "== C08 ctx_blocks / kernels_override config + pinned override (missing/unpinned/tampered fall back)"
clang++ -std=c++17 -O1 -g -fsanitize=address,undefined -Wall "${INC[@]}" tests/unit_c08.cpp -o /tmp/unit_c08 -lcrypto && /tmp/unit_c08 "$C8/kernels_nb3.bin" "$C8/kernels_nb4.bin"
echo "== bundle validators fuzz (mutated REAL tokenizer/kernels/index/mtp files, ASan/UBSan)"
clang++ -std=c++17 -O1 -g -fsanitize=address,undefined -Wno-deprecated-declarations "${INC[@]}" tests/validate_driver.cpp -o /tmp/validate_driver -lcrypto -pthread
if [ -d "$W/build/bundle-9b" ]; then python3 tests/fuzz_bundle.py "$W/build/bundle-9b" 5 | tail -2; python3 tests/fuzz_bundle.py "$W/build/bundle-9b" 99 | tail -1 | grep -q CLEAN || { echo "bundle fuzz FAILED"; exit 1; }; else echo "(bundle absent: skipped)"; fi
echo "== mock-engine generation harness (real backend + tokenizer, scripted engine)"
clang++ -std=c++17 -O1 -g -fsanitize=address,undefined -Wno-deprecated-declarations "${INC[@]}" -I"$ST" -Ibuild/engine -c src/garlic_backend.cpp -o /tmp/gb_asan.o
clang -std=gnu11 -O1 -g -fsanitize=address,undefined -Wno-everything -Ibuild/engine -c build/engine/tokenizer.c -o /tmp/tok_asan.o
clang++ -std=c++17 -O1 -g -fsanitize=address,undefined -Wno-deprecated-declarations "${INC[@]}" -I"$ST" -Ibuild/engine tests/mock_engine_host.cpp /tmp/gb_asan.o /tmp/tok_asan.o -lcrypto -lm -pthread -o /tmp/mock_engine_host
if [ -d "$W/build/bundle-9b" ]; then mkdir -p /tmp/me_scratch; ASAN_OPTIONS=detect_leaks=0 /tmp/mock_engine_host "$W/build/bundle-9b" "$W/trusted-assets.json" /tmp/me_scratch 2>&1 | grep -E "^(PASS|FAIL|MOCK|note)"; ASAN_OPTIONS=detect_leaks=0 /tmp/mock_engine_host "$W/build/bundle-9b" "$W/trusted-assets.json" /tmp/me_scratch >/dev/null 2>&1 || { echo "mock-engine harness FAILED"; exit 1; }; else echo "(bundle absent: skipped)"; fi
echo "== real console startup logic on the host (main.cpp + backend + mock engine): autoload, persisted state, swap/release, fence watchdog"
clang++ -std=c++17 -O1 -g -fsanitize=address,undefined -Wno-deprecated-declarations "${INC[@]}" -I"$ST" -Ibuild/engine src/main.cpp src/garlic_backend.cpp tests/mock_app_engine.cpp /tmp/tok_asan.o -lcrypto -lm -pthread -o /tmp/native-app-host
if [ -d "$W/build/bundle-9b" ]; then timeout 400 python3 -W ignore tests/test_app.py 2>&1 | grep -E "^(Ran|OK|FAILED)"; else echo "(bundle absent: skipped)"; fi
echo "== API e2e (ASan/UBSan)";  python3 -I tests/e2e_api.py /tmp/native-host
echo "== API e2e (TSan)";        python3 -I tests/e2e_api.py /tmp/native-host-tsan
echo "== tools (smoke.py vs real server, diagnose_boot.py)"; NATIVE_HOST_BIN=/tmp/native-host python3 -W ignore tests/test_tools.py 2>&1 | tail -3
echo "== real clients (ollama CLI, Claude Code CLI)"; NATIVE_HOST_BIN=/tmp/native-host python3 -W ignore tests/test_clients.py 2>&1 | tail -3
echo "== official SDKs (openai, anthropic)"; NATIVE_HOST_BIN=/tmp/native-host python3 -W ignore tests/test_sdk.py 2>&1 | tail -3
echo "== soak (8 workers, chaos aborts; ASan/UBSan then TSan)"; NATIVE_HOST_BIN=/tmp/native-host python3 -W ignore tests/test_soak.py 2>&1 | tail -3; NATIVE_HOST_BIN=/tmp/native-host-tsan SOAK_SECONDS=10 python3 -W ignore tests/test_soak.py 2>&1 | tail -3
echo "== hostile-JSON fuzzing + regressions (ASan/UBSan)"; NATIVE_HOST_BIN=/tmp/native-host python3 -W ignore tests/test_fuzz.py 2>&1 | tail -3
echo "== trust-boundary CIDR code vs Python ipaddress oracle"; rm -f /tmp/cidr_driver; python3 -W ignore tests/test_cidr.py 2>&1 | tail -3
echo "== tool-call parser/folding vs the gateway Python reference (differential)"; rm -f /tmp/tools_driver; python3 -W ignore tests/test_tools_diff.py 2>&1 | tail -3
echo "== continuous log capture (fake KLOG/FTP/API servers)"; python3 -W ignore tests/test_capture.py 2>&1 | tail -3
echo "== model staging tool (resume, models.json merge, containment)"; python3 -W ignore tests/test_stage_model.py 2>&1 | tail -3
echo "== operator install page matches code/package"; python3 -W ignore tests/test_install_doc.py 2>&1 | tail -3
echo "== runbook matches code (config keys/defaults, verdicts)"; NATIVE_HOST_BIN=/tmp/native-host python3 -W ignore tests/test_docs.py 2>&1 | tail -3
echo "== garlic backend harness (real bundle + engine overlay vs SDK fault stubs)"
python3 tools/prepare_engine.py >/dev/null; python3 "$R/tools/c08/c08_overlay.py" "$A/build/engine" >/dev/null
ST="$W/tests/sdk_stubs"; mkdir -p /tmp/gh_scratch
clang++ -std=c++17 -O1 -g -Wall -Wno-deprecated-declarations "${INC[@]}" -I"$ST" -Ibuild/engine -c src/garlic_backend.cpp -o /tmp/gb.o
for f in engine tokenizer; do clang -std=gnu11 -O1 -g -funwind-tables -Wno-everything -I"$ST" -Ibuild/engine -c build/engine/$f.c -o /tmp/$f.o; done
clang++ -std=c++17 -O1 -g -Wno-deprecated-declarations -funwind-tables "${INC[@]}" -I"$ST" -Ibuild/engine tests/garlic_host.cpp /tmp/gb.o /tmp/engine.o /tmp/tokenizer.o -lcrypto -lm -pthread -o /tmp/garlic_host
if [ -d "$W/build/bundle-9b" ]; then /tmp/garlic_host "$W/build/bundle-9b" "$W/trusted-assets.json" /tmp/gh_scratch 2>&1 | grep -E "^(discover|load|tampered|PASS)"; else echo "(bundle not present: skipped)"; fi
echo "== tools again with real harness output"; NATIVE_HOST_BIN=/tmp/native-host python3 -W ignore tests/test_tools.py 2>&1 | tail -3
echo "== gateway integration + whole repo suite"
cd "$R"; NATIVE_HOST_BIN=/tmp/native-host python3 -W ignore -m unittest discover -s tests 2>&1 | grep -E "^(Ran|OK|FAILED)"
echo "== agents: round-robin admission, one speaker per console"; NATIVE_HOST_BIN=/tmp/native-host python3 -W ignore "$A/tests/test_agents.py" 2>&1 | tail -3
echo "== trial slots and the deploy tool"; bash "$A/tools/test_slot.sh" 2>&1 | grep -E "^(Ran|OK|FAILED)"
echo "ALL HOST CHECKS PASSED"
