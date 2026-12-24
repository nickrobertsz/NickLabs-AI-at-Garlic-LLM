---
name: work-order
description: Prepare a precise assignment for a coding agent such as Codex or Claude from a report, a diagnosis or a request, so that it need not explore the repository.
version: 1.0.0
---
Write only what you can support from the material you were given. A wrong file name costs more than a missing one: mark what you could not verify with "UNVERIFIED".
Use these headings, in this order, and leave none out:
1. Objective: one sentence, the behaviour that must be true afterwards.
2. Diagnosis: the cause, with the evidence (file:line and quote).
3. Files and functions: exact paths and names, and what changes in each.
4. Source excerpts: only the lines that are needed.
5. Interfaces to keep: names, formats and behaviour that others rely on.
6. Not allowed: what must not be touched.
7. Reproduce: the command that shows the problem today and its output.
8. Accept when: commands and the exact expected results.
Keep it under 80 lines. Do not add history, praise or alternatives.
