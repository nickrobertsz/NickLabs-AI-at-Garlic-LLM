# Skills

A skill is a folder with a `SKILL.md`: a few lines that say when it helps, then instructions. It is the same format that Claude Code and Codex use, so one
folder can serve all of them. The hub adds a skill to a request **only when the request asks for it**.

```
skills/log-analysis/SKILL.md          ---
                                      name: log-analysis
                                      description: Read compiler output, crash logs ... and find the first real error
                                      version: 1.0.0
                                      ---
                                      1. Find the FIRST error in time order. ...
skills/log-analysis/reference.md      optional material, read only on demand
```

## Use one

| How | Example |
|---|---|
| Any client that can send a header | `X-Skills: log-analysis` or `X-Skills: log-analysis,tech-report` |
| In the JSON body | `"skills": ["log-analysis"]` |
| Terminal | `./nlag chat qwen3.5-9b-garlic "..." --skills log-analysis` |
| MCP | `fleet_chat` with `skills`; `skills_list` and `skill_load` for a model that chooses by itself |
| Let the hub choose | `X-Skills: auto` |

`auto` compares the words of the **first** user message with the descriptions and adds the best one, or none when nothing fits clearly. Later messages do not
change the choice, so the console can keep reusing the conversation it has already read. It is a word comparison, not a second model: naming the skill is more reliable.

The answer says what was used: `X-NickLabs-Skills: log-analysis@1.0.0` (or `none`). It is also in the hub log.

## Install and list

Put the folder into `skills/` in the hub's data folder, or name other folders in `NLAG_SKILLS` (separated by `:`; `;` on Windows). The hub reads them for each
request, so there is no restart. The same name in two places: the first one wins (`NLAG_SKILLS`, data folder, the skills that come with the hub).

`./nlag skills` lists what the hub has, `./nlag skills NAME` prints one, and `./nlag skills --here` shows the skills of your own computer
(`.claude/skills`, `.codex/skills` and `.agents/skills` in the project and in your home folder), which the MCP bridge can also use.

## Limits, on purpose

* A skill is text. It never adds a tool, never runs a script, and never changes what a key may do. `allowed-tools` is only compared with the tools a request already has.
* At most 4 skills in a request and 12,000 bytes of instructions each. Larger ones are refused, not cut: move details into reference files.
* Instructions use the console's context and reading time. The skills that come with the hub need about 250 to 400 tokens each.
* Read a skill from somebody else before you install it: its text can steer the model as much as your own system prompt.

Included: `gcn-compute`, `native-cpp`, `log-analysis`, `work-order`, `numeric-check`, `test-writing`, `tech-report`.
