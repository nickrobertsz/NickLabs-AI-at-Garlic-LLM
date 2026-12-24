#!/usr/bin/env bash
# C10 trial slots on the host. NLAG_BUILD_ROOT = folder with vendor/json.hpp and tests/sdk_stubs (the ps4-worker folder).
set -euo pipefail
A="$(cd "$(dirname "$0")/.." && pwd)"; W="${NLAG_BUILD_ROOT:-$(dirname "$A")/ps4-worker}"; O="$A/build/slot"; mkdir -p "$O"; cd "$A"
python3 tools/prepare_engine.py >/dev/null; python3 ../tools/c08/c08_overlay.py build/engine >/dev/null
inc=(-Isrc -Ibuild/engine "-I$W/vendor" "-I$W/tests/sdk_stubs" -Wno-deprecated-declarations)
clang -std=gnu11 -O1 -Wno-everything "${inc[@]}" -c build/engine/tokenizer.c -o "$O/tok.o"
clang++ -std=c++17 -O1 "${inc[@]}" -c src/garlic_backend.cpp -o "$O/gb.o"; clang++ -std=c++17 -O1 "${inc[@]}" -c tests/mock_app_engine.cpp -o "$O/mock.o"
b() { local out=$1; shift; clang++ -std=c++17 -O1 -g -Wall "${inc[@]}" "$@" src/main.cpp "$O/gb.o" "$O/mock.o" "$O/tok.o" -lcrypto -lm -pthread -o "$O/$out"; }
b pkg; b good '-DNATIVE_BUILD="trial-good"'; b crash '-DNATIVE_BUILD="trial-crash"' -DNATIVE_TEST_FAULT=1; b hang '-DNATIVE_BUILD="trial-hang"' -DNATIVE_TEST_FAULT=2
export SLOT_PKG="$O/pkg" SLOT_GOOD="$O/good" SLOT_CRASH="$O/crash" SLOT_HANG="$O/hang"
python3 -W ignore tests/test_slot.py
if [ -f tests/test_trial.py ]; then python3 -W ignore tests/test_trial.py; fi
