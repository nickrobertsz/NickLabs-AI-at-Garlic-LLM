# Two-way MCP bridge

`nlag_hub/mcp.py` is a stdio [Model Context Protocol](https://modelcontextprotocol.io)
server that connects an MCP client (Claude Code, Claude Desktop, any MCP host) to your
PS4 fleet through the hub — in **both directions**:

- **Forward** (client → fleet): run inference on a chosen console over the OpenAI
  (`/v1/chat/completions`) or Claude (`/v1/messages`) pathway the hub already serves.
- **Reverse** (model → host): give the model sandboxed host-side tools it can call back
  into — read and search files under allow-listed roots, and append to / query a shared
  JSONL ledger. An agent running on a console can both be driven by a client and reach
  back for evidence and shared memory.

It uses only the Python standard library.

## Tools

| Tool | Direction | Purpose |
|---|---|---|
| `fleet_status` | forward | List the consoles/models the hub can route to. |
| `fleet_chat` | forward | Inference on a console (`console`, `prompt`, `system?`, `skills?`, `pathway`, `model?`, `max_tokens?`). |
| `read_file` | reverse | Read a file under an allow-listed root. |
| `search` | reverse | Regex-search files under an allow-listed root. |
| `ledger_append` | reverse | Append a record to the shared JSONL ledger. |
| `ledger_query` | reverse | Read recent ledger records, optionally filtered. |
| `skills_list` | reverse | Installed [skills](SKILLS.md), or only those that fit a `task`. |
| `skill_load` | reverse | The instructions of one skill, or one of its reference files. Scripts are returned as text, never run. |

## Configuration (environment)

| Variable | Default | Meaning |
|---|---|---|
| `NLAG_URL` | `http://127.0.0.1:8080` | Hub base URL. |
| `NLAG_API_KEY` | *(empty)* | Bearer / `x-api-key` if the hub requires one. |
| `NLAG_CA` | *(system)* | CA bundle, for an `https://` hub with a private CA. |
| `NLAG_MCP_ROOTS` | *(empty — reverse file tools disabled)* | `os.pathsep`-separated absolute dirs the reverse tools may read. |
| `NLAG_MCP_LEDGER` | *(empty)* | Path to the shared JSONL ledger. |
| `NLAG_MCP_MODEL` | `qwen3.5-9b-garlic` | Default model the fleet tools request. |

The reverse file tools refuse any path outside `NLAG_MCP_ROOTS` (resolved, symlink-safe),
so point them only at the directories you want the model to see.

## Run

```bash
cd nickai/hub
NLAG_URL=http://127.0.0.1:8080 \
NLAG_MCP_ROOTS=/path/to/evidence \
NLAG_MCP_LEDGER=/path/to/ledger.jsonl \
python3 nlag_hub/mcp.py
```

### Register with Claude Code

```json
{
  "mcpServers": {
    "nlag-twoway": {
      "command": "python3",
      "args": ["nickai/hub/nlag_hub/mcp.py"],
      "env": {
        "NLAG_URL": "http://127.0.0.1:8080",
        "NLAG_MCP_ROOTS": "/path/to/evidence",
        "NLAG_MCP_LEDGER": "/path/to/ledger.jsonl"
      }
    }
  }
}
```

Tests: `python3 -m unittest tests.test_mcp` (from `nickai/`).
