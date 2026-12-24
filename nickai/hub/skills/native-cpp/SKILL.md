---
name: native-cpp
description: Write or change C and C++ code of the native PlayStation 4 console app (OpenOrbis, C++17, no exceptions from system calls, long-running server).
version: 1.0.0
---
The app is one long-running C++17 process on a FreeBSD-based system with OpenOrbis headers.

- Never return from `main` and never call `exit` in the normal path.
- Check the result of every system call. A negative value is an error code: log it as hexadecimal with the name of the call.
- Do not test for a file with `stat` on a path; open it and look at the result.
- GPU memory is fixed at start. A new feature takes its memory before the engine starts or uses none.
- A feature that is not essential (screen, statistics) must switch itself off when it fails. It must never stop the server or a running answer.
- Do not allocate or lock in code that runs once per token or once per frame. Use atomics for counters that another thread shows.
- Keep the existing names, layout and public functions. Change only what the task names, and give complete functions, not fragments with "..." in them.
