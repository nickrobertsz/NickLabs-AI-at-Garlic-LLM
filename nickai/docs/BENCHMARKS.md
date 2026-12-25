# Benchmarks on a PS4

62 tasks of our own, checked by a program: 16 math, 16 code (the program is run), 10 reading and analysing text, 10 following instructions exactly, 10 agent tasks with tools. December 24 and 25, 2026, one standard PS4, app 00.18, screen on (the first part of the run with 2 loops still used 00.17, which has the same engine).

| | Dory 1 loop | **Dory 2 loops** | Dory 3 loops | Dory 4 loops | Qwen3.5 9B, thinking | Qwen3.5 9B, no thinking |
|---|---|---|---|---|---|---|
| **Right answers** | 43 | **54** | 54 | 53 | 49 | 32 |
| Out of 100 | 69 | **87** | 87 | 85 | 79 | 52 |
| Math (16) | 16 | 15 | 15 | 16 | 14 | 12 |
| Code (16) | 6 | 10 | 11 | 10 | 8 | 2 |
| Text (10) | 5 | 10 | 10 | 8 | 9 | 2 |
| Instructions (10) | 9 | 10 | 9 | 10 | 9 | 9 |
| Agent (10) | 7 | 9 | 9 | 9 | 9 | 7 |
| Wrong because cut off at the length limit | 3 | 0 | 0 | 1 | 1 | 1 |
| Minutes for all tasks | 76 | 96 | 121 | 146 | 71 | 13 |

## Which one to use

| For | Use |
|---|---|
| Most work, code, agents, reading texts | Dory 2.0 4B with 2 loops (its default) |
| Similar work when time matters more | Qwen3.5 9B with thinking |
| Short, simple requests | Qwen3.5 9B without thinking |

More than two loops cost time and gave no measurable gain.

## Skills

Seven of these tasks have a matching skill of the hub. The 9B with thinking solved 6 of them without the skill and 3 with it. In one of the three lost tasks the content was right, but the skill's own rules (name the source) broke the requested format. The other two answers were wrong. So a skill is not an improvement by itself; use one only where you have seen it help. Dory was not tested with skills.

## Limits of these numbers

Every task ran once per setting. Differences of a few tasks can be chance. The tasks are ours and small, so the scores cannot be compared with published benchmarks.
