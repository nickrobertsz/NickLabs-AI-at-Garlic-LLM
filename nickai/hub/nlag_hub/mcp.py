#!/usr/bin/env python3
"""Two-way MCP bridge for the NickLabs AI at Garlic LLM hub.

A stdio Model Context Protocol server that works in BOTH directions:

  forward  (client -> PS4 fleet):  run inference on a chosen console through the hub,
                                   over the OpenAI (/v1/chat/completions) or Claude
                                   (/v1/messages) compatible pathway.
  reverse  (agent -> host tools):  give the model sandboxed host-side tools it can call
                                   back into -- read and search files under allow-listed
                                   roots, and append to / query a shared JSONL ledger.

So an agent running on a PS4 can both *be driven by* an MCP client and *reach back* for
evidence and shared memory. Standard library only (urllib); no extra dependencies.

Config (env):
  NLAG_URL         hub base URL             (default http://127.0.0.1:8080)
  NLAG_API_KEY     bearer/x-api-key, if the hub requires one (default empty)
  NLAG_MCP_ROOTS   os.pathsep-separated absolute dirs the reverse tools may read
  NLAG_MCP_LEDGER  path to a JSONL ledger file for ledger_append / ledger_query
  NLAG_MCP_MODEL   default model name the fleet tools request (default qwen3.5-9b-garlic)

Run:  python3 -m nlag_hub.mcp         (or add to an MCP client's server list)
"""
import json, os, re, ssl, sys, time, urllib.request

try:
    from . import skills
except ImportError:   # started as a file: python3 nlag_hub/mcp.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from nlag_hub import skills

# Config is read from the environment per call, so one process can be reconfigured
# and tests can set env without reimporting.
def _url():       return os.environ.get('NLAG_URL', 'http://127.0.0.1:8080').rstrip('/')
def _api_key():   return os.environ.get('NLAG_API_KEY', '').strip()
def _def_model(): return os.environ.get('NLAG_MCP_MODEL', 'qwen3.5-9b-garlic')
def _ledger():    return os.environ.get('NLAG_MCP_LEDGER', '').strip()
def _roots():     return [os.path.realpath(p) for p in os.environ.get('NLAG_MCP_ROOTS', '').split(os.pathsep) if p]


def _http(path, body=None, headers=None, timeout=180):
    url, key = _url(), _api_key()
    h = {'Content-Type': 'application/json'}
    if key:
        h['Authorization'] = 'Bearer ' + key
    h.update(headers or {})
    req = urllib.request.Request(url + path, json.dumps(body).encode() if body is not None else None, h,
                                 method='POST' if body is not None else 'GET')
    ctx = None
    if url.startswith('https'):
        ctx = ssl.create_default_context(cafile=os.environ['NLAG_CA']) if os.environ.get('NLAG_CA') else ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
        return json.load(r)


def _safe(path):
    """Resolve `path` and require it to live under one of the allow-listed roots."""
    rp = os.path.realpath(path)
    roots = _roots()
    if not roots:
        raise PermissionError('no NLAG_MCP_ROOTS configured; reverse file tools are disabled')
    if not any(rp == root or rp.startswith(root + os.sep) for root in roots):
        raise PermissionError(f'path is outside the allow-listed roots: {path}')
    return rp


# ---- tool implementations ---------------------------------------------------
def t_fleet_status(_):
    d = _http('/v1/models')
    out = []
    for m in d.get('data', d.get('models', [])):
        nl = m.get('nicklabs', {})
        out.append({'id': m.get('id') or m.get('name'), 'available': nl.get('available', m.get('available')),
                    'status': nl.get('status')})
    return out


def t_fleet_chat(a):
    dm = _def_model()
    model = a.get('model') or (f"{a['console']}/{dm}" if a.get('console') else dm)
    sysmsg, prompt, mx = a.get('system'), a['prompt'], int(a.get('max_tokens', 800))
    extra = {'skills': a['skills']} if a.get('skills') else {}
    if a.get('pathway', 'openai') == 'anthropic':
        body = {'model': model, 'max_tokens': mx, 'messages': [{'role': 'user', 'content': prompt}], **extra}
        if sysmsg:
            body['system'] = sysmsg
        key = _api_key()
        r = _http('/v1/messages', body, {'x-api-key': key, 'anthropic-version': '2023-06-01'} if key else {'anthropic-version': '2023-06-01'})
        text = ''.join(b.get('text', '') for b in r.get('content', []))
    else:
        msgs = ([{'role': 'system', 'content': sysmsg}] if sysmsg else []) + [{'role': 'user', 'content': prompt}]
        r = _http('/v1/chat/completions', {'model': model, 'max_tokens': mx, 'messages': msgs, **extra})
        text = r['choices'][0]['message']['content']
    return {'model': r.get('model'), 'text': text}


def t_read_file(a):
    rp = _safe(a['path'])
    off, lim = int(a.get('offset', 0)), int(a.get('max_bytes', 8000))
    with open(rp, 'r', errors='replace') as f:
        f.seek(off)
        return {'path': rp, 'offset': off, 'text': f.read(lim)}


def t_search(a):
    root = _safe(a.get('root') or (_roots()[0] if _roots() else '.'))
    pat = re.compile(a['pattern'], re.I)
    hits, cap = [], int(a.get('max_hits', 60))
    for dirpath, _, files in os.walk(root):
        for fn in files:
            fp = os.path.join(dirpath, fn)
            try:
                with open(fp, 'r', errors='replace') as f:
                    for i, ln in enumerate(f, 1):
                        if pat.search(ln):
                            hits.append({'file': fp, 'line': i, 'text': ln.rstrip()[:200]})
                            if len(hits) >= cap:
                                return hits
            except (OSError, UnicodeError):
                continue
    return hits


def t_ledger_append(a):
    ledger = _ledger()
    if not ledger:
        raise PermissionError('no NLAG_MCP_LEDGER configured')
    rec = {'ts': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **a['record']}
    os.makedirs(os.path.dirname(ledger) or '.', exist_ok=True)
    with open(ledger, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    return {'appended': True, 'ledger': ledger}


def t_ledger_query(a):
    ledger = _ledger()
    if not ledger or not os.path.exists(ledger):
        return []
    needle = (a.get('contains') or '').lower()
    rows = []
    with open(ledger, errors='replace') as f:
        for ln in f:
            if needle and needle not in ln.lower():
                continue
            try:
                rows.append(json.loads(ln))
            except ValueError:
                pass
    return rows[-int(a.get('limit', 50)):]


def t_skills_list(a):
    found, _ = skills.discover(cli=True)
    if a.get('task'):
        found = {n: found[n] for n in skills.choose(found, a['task'], 5)}
    return [{k: v for k, v in s.info().items() if k in ('name', 'description', 'version')} for s in found.values()]


def t_skill_load(a):
    found, _ = skills.discover(cli=True)
    if a['name'] not in found:
        raise skills.SkillError(f"unknown skill {a['name']!r}")
    s = found[a['name']]
    if a.get('file'):
        return s.read(a['file'], a.get('offset', 0), a.get('max_bytes', 8000))
    return {**s.info(), 'files': s.files(), 'instructions': s.body}


TOOLS = [
    ('skills_list', 'List installed skills (name and one line each), or only those that fit a task.',
     {'type': 'object', 'properties': {'task': {'type': 'string'}}}, t_skills_list),
    ('skill_load', 'Read the instructions of one skill, or one of its reference files. Scripts are returned as text and never run.',
     {'type': 'object', 'properties': {'name': {'type': 'string'}, 'file': {'type': 'string'}, 'offset': {'type': 'integer'},
                                       'max_bytes': {'type': 'integer'}}, 'required': ['name']}, t_skill_load),
    ('fleet_status', 'List consoles/models the hub can route to.', {'type': 'object', 'properties': {}}, t_fleet_status),
    ('fleet_chat', 'Run inference on a PS4 console through the hub (forward direction).',
     {'type': 'object', 'properties': {
         'prompt': {'type': 'string'}, 'system': {'type': 'string'}, 'skills': {'type': 'string', 'description': 'skill names, comma separated, or auto'},
         'console': {'type': 'string', 'description': 'console id, e.g. ps4-1; omit to let the hub route'},
         'model': {'type': 'string'}, 'pathway': {'type': 'string', 'enum': ['openai', 'anthropic']},
         'max_tokens': {'type': 'integer'}}, 'required': ['prompt']}, t_fleet_chat),
    ('read_file', 'Read a file under an allow-listed root (reverse direction).',
     {'type': 'object', 'properties': {'path': {'type': 'string'}, 'offset': {'type': 'integer'},
                                       'max_bytes': {'type': 'integer'}}, 'required': ['path']}, t_read_file),
    ('search', 'Regex-search files under an allow-listed root (reverse direction).',
     {'type': 'object', 'properties': {'pattern': {'type': 'string'}, 'root': {'type': 'string'},
                                       'max_hits': {'type': 'integer'}}, 'required': ['pattern']}, t_search),
    ('ledger_append', 'Append a record to the shared JSONL ledger (reverse direction).',
     {'type': 'object', 'properties': {'record': {'type': 'object'}}, 'required': ['record']}, t_ledger_append),
    ('ledger_query', 'Read recent shared-ledger records, optionally filtered.',
     {'type': 'object', 'properties': {'contains': {'type': 'string'}, 'limit': {'type': 'integer'}}}, t_ledger_query),
]
_IMPL = {name: fn for name, _d, _s, fn in TOOLS}
_LIST = [{'name': n, 'description': d, 'inputSchema': s} for n, d, s, _f in TOOLS]


def _send(obj):
    sys.stdout.write(json.dumps(obj) + '\n')
    sys.stdout.flush()


def serve(stdin=None):
    for line in (stdin or sys.stdin):
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        mid, method = msg.get('id'), msg.get('method')
        if method == 'initialize':
            _send({'jsonrpc': '2.0', 'id': mid, 'result': {
                'protocolVersion': msg.get('params', {}).get('protocolVersion', '2024-11-05'),
                'capabilities': {'tools': {}}, 'serverInfo': {'name': 'nlag-twoway', 'version': '1.0'}}})
        elif method == 'tools/list':
            _send({'jsonrpc': '2.0', 'id': mid, 'result': {'tools': _LIST}})
        elif method == 'tools/call':
            name = msg['params']['name']
            args = msg['params'].get('arguments', {})
            try:
                result = _IMPL[name](args)
                text, err = (result if isinstance(result, str) else json.dumps(result, indent=2)), False
            except Exception as exc:
                text, err = f'{name} failed: {exc}', True
            _send({'jsonrpc': '2.0', 'id': mid, 'result': {'content': [{'type': 'text', 'text': text}], 'isError': err}})
        elif mid is not None:
            _send({'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32601, 'message': 'method not found'}})


if __name__ == '__main__':
    serve()
