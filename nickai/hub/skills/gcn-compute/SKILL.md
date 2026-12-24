---
name: gcn-compute
description: Write or review OpenCL compute kernels for the PlayStation 4 GPU (AMD GCN 2, Liverpool), including shaders, workgroups, barriers, LDS and memory order.
version: 1.0.0
---
The GPU is GCN 2: 18 compute units, waves of 64 work items, 32 KiB of LDS per group, 16-byte vector loads are the fastest path to memory.

1. Decide first who writes each address. Two work items must never write the same address, and a kernel must give the same result in any order of its groups. A test that runs groups in order does not find this mistake.
2. A barrier only synchronises one group. Never use it to wait for another group: split the work into two dispatches.
3. Every work item of a group must reach every barrier. No barrier inside an `if` or a loop whose length differs between items.
4. There is no fp16 arithmetic. Load halves with `vload_half`, compute in float, store with `vstore_half`.
5. Integer division and 64-bit integers are slow. Precompute offsets, use `mad24`/`mul24` when values fit in 24 bits.
6. Keep one buffer read-only or write-only per kernel where possible, and mark pointers `restrict` only when they really never overlap.
7. The last, partly filled block is where most errors are. Check n = 1, n = 63, 64, 65 and the maximum by hand.
Before you answer, name every buffer, its size in elements and the largest index you access. If you do not know a size, say so instead of guessing.
