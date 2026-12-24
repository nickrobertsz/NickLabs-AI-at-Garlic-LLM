"""Tests for the two-way MCP bridge (nlag_hub.mcp): protocol, sandboxed reverse tools,
and the forward fleet tools (with the hub HTTP call stubbed)."""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hub'))

from nlag_hub import mcp  # noqa: E402


def drive(lines):
    """Feed JSON-RPC lines to serve() and return the parsed responses."""
    out = io.StringIO()
    old = sys.stdout
    sys.stdout = out
    try:
        mcp.serve(stdin=iter(json.dumps(m) + "\n" for m in lines))
    finally:
        sys.stdout = old
    return [json.loads(l) for l in out.getvalue().splitlines() if l.strip()]


class Protocol(unittest.TestCase):
    def test_initialize_and_list(self):
        r = drive([{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                   {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}])
        self.assertEqual(r[0]["result"]["serverInfo"]["name"], "nlag-twoway")
        names = {t["name"] for t in r[1]["result"]["tools"]}
        self.assertEqual(names, {"fleet_status", "fleet_chat", "read_file", "search",
                                 "ledger_append", "ledger_query", "skills_list", "skill_load"})

    def test_starts_as_a_file(self):
        import subprocess
        f = Path(__file__).resolve().parents[1] / 'hub/nlag_hub/mcp.py'
        ask = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "skills_list", "arguments": {"task": "find the first error in this compiler log"}}}
        out = subprocess.run([sys.executable, str(f)], input=json.dumps(ask) + "\n", capture_output=True, text=True, timeout=60)
        self.assertIn('log-analysis', out.stdout, out.stderr)

    def test_unknown_method(self):
        r = drive([{"jsonrpc": "2.0", "id": 9, "method": "nope"}])
        self.assertEqual(r[0]["error"]["code"], -32601)


class ReverseTools(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        os.environ["NLAG_MCP_ROOTS"] = self.d
        os.environ["NLAG_MCP_LEDGER"] = os.path.join(self.d, "ledger.jsonl")
        (Path(self.d) / "fw.txt").write_text("line one\nNOPASSWD root ALL\nthird line\n")

    def _call(self, name, args):
        r = drive([{"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": name, "arguments": args}}])
        return r[0]["result"]

    def test_read_and_search(self):
        res = self._call("read_file", {"path": os.path.join(self.d, "fw.txt")})
        self.assertFalse(res["isError"])
        self.assertIn("NOPASSWD", res["content"][0]["text"])
        res = self._call("search", {"pattern": "NOPASSWD", "root": self.d})
        hits = json.loads(res["content"][0]["text"])
        self.assertEqual(hits[0]["line"], 2)

    def test_sandbox_blocks_escape(self):
        res = self._call("read_file", {"path": "/etc/passwd"})
        self.assertTrue(res["isError"])
        self.assertIn("outside", res["content"][0]["text"])

    def test_ledger_roundtrip(self):
        self._call("ledger_append", {"record": {"agent": "t", "note": "hello"}})
        res = self._call("ledger_query", {"contains": "hello"})
        rows = json.loads(res["content"][0]["text"])
        self.assertEqual(rows[-1]["note"], "hello")
        self.assertIn("ts", rows[-1])


class ForwardTools(unittest.TestCase):
    def setUp(self):
        self._http = mcp._http
        self.calls = []

        def fake(path, body=None, headers=None, timeout=180):
            self.calls.append((path, body, headers))
            if path == "/v1/models":
                return {"data": [{"id": "native-fat/qwen3.5-9b-garlic",
                                  "nicklabs": {"available": True, "status": "ready"}}]}
            if path == "/v1/chat/completions":
                return {"model": body["model"],
                        "choices": [{"message": {"content": "hi from " + body["model"]}}]}
            if path == "/v1/messages":
                return {"model": body["model"], "content": [{"type": "text", "text": "claude-path"}]}
            raise AssertionError(path)

        mcp._http = fake

    def tearDown(self):
        mcp._http = self._http

    def test_fleet_status(self):
        res = mcp.t_fleet_status({})
        self.assertTrue(res[0]["available"])

    def test_fleet_chat_openai_default_model(self):
        os.environ["NLAG_MCP_MODEL"] = "qwen3.5-9b-garlic"
        res = mcp.t_fleet_chat({"console": "native-slim", "prompt": "x"})
        self.assertEqual(self.calls[-1][0], "/v1/chat/completions")
        self.assertEqual(res["model"], "native-slim/qwen3.5-9b-garlic")
        self.assertIn("hi from", res["text"])

    def test_fleet_chat_anthropic_pathway(self):
        res = mcp.t_fleet_chat({"model": "native-fat/qwen3.5-9b-garlic",
                                "pathway": "anthropic", "prompt": "x"})
        self.assertEqual(self.calls[-1][0], "/v1/messages")
        self.assertEqual(res["text"], "claude-path")


if __name__ == "__main__":
    unittest.main()
