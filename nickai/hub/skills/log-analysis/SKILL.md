---
name: log-analysis
description: Read compiler output, crash logs, server logs or test logs and find the first real error, its cause and the evidence for it.
version: 1.0.0
---
1. Find the FIRST error in time order. Later errors are often its results.
2. Quote the line exactly as it is in the log, with its line number or time. Never repair or shorten a quote.
3. Separate three things: what the log shows, what follows from it, and what you only suspect.
4. Name files, functions and addresses only when they are in the log. If the log does not contain the cause, say "not in this log" and name the one extra piece of information that would show it.
5. Warnings, retries that worked and messages at shutdown are not the cause unless the log links them.
Answer in this form:
Error: (quote and place)
Cause: (one or two sentences; "certain" or "likely")
Evidence: (quotes)
Next step: (one command or one change)
