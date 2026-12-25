# The picture on the TV, and who wrote it

The console app draws a picture of its own state on the TV (see the [user guide](USER-GUIDE.md#what-the-tv-shows)). The panels were written by **Dory 2.0 4B running on the PS4 itself**, one function at a time. The frame around them, the drawing functions and the checks were written by Claude (Anthropic).

How it went:

1. Each task described one panel, its box and the drawing functions. Dory's answer was compiled on a PC with the memory and undefined-behaviour checkers on, drawn with six example states and checked.
2. When a check failed, Dory got its own code and the exact message back, at most five tries a round.
3. Round 1 (2 passes): the checks accepted 7 of 8 parts, but reading the code and looking at the picture showed that 4 of the 7 were wrong. The checks were too weak: they now also catch overlapping text, text below its box, the order of the log and the shape of the curve.
4. Round 2 (4 passes): 4 of the remaining 5 parts passed, on the first try.

| Part (`app/dash/`) | What it does | Result |
|---|---|---|
| `text.inc` | numbers with commas, durations | Dory, unchanged |
| `numbers.inc` | context, graphics memory, requests, tokens | Dory, unchanged |
| `mood.inc` | when a problem or heat interrupts the figures | Dory, unchanged |
| `phrases.inc` | shuffled phrases while the model thinks | Dory, unchanged |
| `log.inc` | the last log lines | Dory, unchanged |
| `header.inc` | name, model, address, build, temperature | Dory; two heights adjusted by hand |
| `activity.inc` | reading, thinking, writing, problems | Dory; spacing and two colours adjusted by hand |
| `speed.inc` | speed over the last two minutes | Dory; the scale was wrong in every try and was corrected by hand |

## The figures on the right

The right quarter belongs to Labito and Garlico (`app/src/nplay.hpp`, written by Claude). They are jointed figures cut from the approved pictures, and everything they do is decided while it runs: football with passes, tricks and mistakes, table tennis to five points, dancing, chatting, a bad idea, reading, sleeping. The state of the console chooses what is likely (they read while a prompt is read, and only sleep when little happens); a real problem or a chip above 85 °C interrupts any game. Labito's rings show his mood: blue calm, green happy, yellow worried, red angry.

On the PS4 one picture takes about 24 ms of one processor core, at up to 30 pictures a second. Dory writes at 32.3 tokens/s with the picture and 32.7 without any. If drawing ever becomes too slow, the app shows fewer pictures.

The mascots are Labito (NickLabs) and Garlico, who comes from the logo of Leonardo Alegría's Garlic LLM. Garlico was drawn for this project and is not an official part of Garlic LLM.
