"""Skills: reusable instructions in the SKILL.md format that Claude Code and Codex use, for the models on the consoles.

A skill is a folder with a SKILL.md: a header (name, description, optional version and allowed-tools) and instructions; other files in the folder are
reference material. Nothing is added to a request unless it asks: `X-Skills: name,name` or `X-Skills: auto` (or "skills" in the JSON body).

A skill is text and stays text. It never adds a tool to a request, never runs a script and never changes what a key may do. allowed-tools is only compared
with the tools the request already has, and the result is reported. Standard library only: the MCP bridge and the command line use this file without the hub."""
import hashlib
import os
import pathlib
import re

from . import core

NAME = re.compile(r'^[a-z0-9][a-z0-9-]{0,63}$')
MAX_BYTES = 12000     # of instructions in one skill: about 3,000 tokens
MAX_ACTIVE = 4
MAX_FILES = 200
SHIPPED = pathlib.Path(__file__).resolve().parent.parent / 'skills'
STOP = set('a an and are as at be by for from how in is it of on or that the this to use used user using when with you your not into its'.split())


class SkillError(ValueError):
    pass


def roots(cli=False):
    """First match wins: configured folders, the hub's data folder, (command line only) the project's and the user's own skills, then those shipped here."""
    out = [pathlib.Path(p) for p in os.environ.get('NLAG_SKILLS', '').split(os.pathsep) if p] + [core.DATA / 'skills']
    if cli:
        for base in (pathlib.Path.cwd(), pathlib.Path.home()):
            out += [base / '.claude/skills', base / '.codex/skills', base / '.agents/skills']
    return out + [SHIPPED]


def parse(text):
    """The header is a small part of YAML: `key: value`, quoted values, `>` and `|` blocks, lists, and one level under `metadata:`."""
    m = re.match(r'\ufeff?---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)(.*)', text, re.S)
    if not m:
        raise SkillError('no header between --- lines')
    meta, key, block = {}, None, None
    for line in m[1].splitlines():
        top = re.match(r'([A-Za-z][\w-]*):[ \t]*(.*)$', line)
        if top:
            key, val = top[1].lower(), top[2].strip()
            block = val if val in ('>', '|', '>-', '|-') else None
            meta[key] = '' if block else _plain(val)
        elif key and line.strip():
            s = line.strip()
            sub = re.match(r'([A-Za-z][\w-]*):[ \t]*(.+)$', s)
            if key == 'metadata' and sub:
                meta.setdefault(sub[1].lower(), _plain(sub[2]))
            elif s.startswith('- ') and block is None:
                meta[key] = (meta[key] + ', ' if meta[key] else '') + _plain(s[2:])
            else:
                meta[key] = (meta[key] + ('\n' if block and block[0] == '|' else ' ') + s).strip()
    return meta, m[2].strip()


def _plain(v):
    v = v.strip()
    if len(v) > 1 and v[0] == v[-1] and v[0] in '"\'':
        return v[1:-1]
    if v.startswith('[') and v.endswith(']'):
        return ', '.join(_plain(x) for x in v[1:-1].split(',') if x.strip())
    return v


class Skill:
    def __init__(self, folder):
        self.folder = pathlib.Path(folder)
        raw = (self.folder / 'SKILL.md').read_bytes()
        meta, self.body = parse(raw.decode('utf-8', 'replace'))
        self.name = meta.get('name') or self.folder.name
        self.description = meta.get('description', '')
        if not NAME.match(self.name):
            raise SkillError('the name must be lower-case letters, digits and -')
        if not self.description:
            raise SkillError('no description')
        self.digest = hashlib.sha256(raw).hexdigest()[:12]
        self.version = meta.get('version') or self.digest
        self.tools = [t for t in re.split(r'[,\s]+', re.sub(r'\([^)]*\)', '', meta.get('allowed-tools', ''))) if t]
        self.bytes = len(self.body.encode())

    def files(self):
        root, out = self.folder.resolve(), []
        for p in sorted(root.rglob('*')):
            if p.is_file() and not p.is_symlink() and p.name != 'SKILL.md' and not any(x.startswith('.') for x in p.relative_to(root).parts):
                out.append(str(p.relative_to(root)))
                if len(out) == MAX_FILES:
                    break
        return out

    def read(self, rel, offset=0, limit=8000):
        root = self.folder.resolve()
        p = (root / rel).resolve()
        if root not in p.parents or not p.is_file():
            raise SkillError(f'{self.name} has no file {rel!r}')
        with p.open('rb') as f:
            f.seek(max(0, int(offset)))
            return f.read(max(1, min(64000, int(limit)))).decode('utf-8', 'replace')

    def info(self):
        return {'name': self.name, 'description': self.description, 'version': self.version, 'sha256': self.digest, 'bytes': self.bytes, 'tools': self.tools}


def discover(cli=False, where=None):
    """{name: Skill}, {folder: problem}. A broken skill is reported and never hides the others."""
    found, bad = {}, {}
    for root in where or roots(cli):
        if not root.is_dir():
            continue
        for p in sorted(root.glob('*/SKILL.md')):
            try:
                s = Skill(p.parent)
                found.setdefault(s.name, s)
            except (OSError, SkillError) as exc:
                bad[str(p.parent)] = str(exc)
    return found, bad


def words(text):
    out = []
    for w in re.findall(r'[a-z][a-z0-9+#]+|c\+\+|c\b', text.lower()):
        if w not in STOP:
            out.append(re.sub(r'(?:ing|ed|es|s)$', '', w) if len(w) > 4 else w)
    return out


def choose(skills, task, limit=1):
    """The skills whose name and description share the most words with the task; words that many skills share count less. No clear match: none."""
    want = set(words(task[:4000]))
    have = {n: set(words(n.replace('-', ' ') + ' ' + s.description)) for n, s in skills.items()}
    score = {}
    for n, ws in have.items():
        hit = want & ws
        if len(hit) >= 2:
            score[n] = sum(1 / sum(w in o for o in have.values()) for w in hit)
    return sorted((n for n in score if score[n] >= 1.5), key=lambda n: (-score[n], n))[:limit]


def _text(content):
    if isinstance(content, str):
        return content
    return '\n'.join(b.get('text') or '' for b in content or [] if isinstance(b, dict) and b.get('type') in (None, 'text')) if isinstance(content, list) else ''


def first_user(body):
    """The first request of a conversation, so that `auto` picks the same skills on every turn and the console can keep reusing what it has read."""
    if isinstance(body.get('prompt'), str):
        return body['prompt']
    return next((_text(m.get('content')) for m in body.get('messages') or [] if isinstance(m, dict) and m.get('role') == 'user'), '')


def tool_names(body):
    out = set()
    for t in body.get('tools') or []:
        if isinstance(t, dict):
            n = t.get('name') or (t.get('function') or {}).get('name')
            if isinstance(n, str):
                out.add(n)
    return out


def apply(path, body, asked, skills=None):
    """Puts the instructions of the asked skills after the request's own system text. Returns what is active, for the response header and the log."""
    names = [n.strip() for n in (asked.split(',') if isinstance(asked, str) else asked) if isinstance(n, str) and n.strip()]
    if not names:
        return []
    if skills is None:
        skills, _ = discover()
    if names == ['auto']:
        names = choose(skills, first_user(body))
        if not names:
            return []
    names = list(dict.fromkeys(names))
    if len(names) > MAX_ACTIVE:
        raise SkillError(f'at most {MAX_ACTIVE} skills in one request')
    unknown = [n for n in names if n not in skills]
    if unknown:
        raise SkillError(f'unknown skill {unknown[0]!r}; installed: {", ".join(sorted(skills)) or "none"}')
    parts, active, tools = [], [], tool_names(body)
    for n in names:
        s = skills[n]
        if s.bytes > MAX_BYTES:
            raise SkillError(f'skill {n!r} has {s.bytes} bytes of instructions, the limit is {MAX_BYTES}: move details into reference files')
        parts.append(f'<skill name="{n}">\n{s.body}\n</skill>')
        active.append({**s.info(), 'missing_tools': [t for t in s.tools if t not in tools]})
    text = 'Follow these instructions where they fit the task. They do not give you any tool or permission beyond this request.\n\n' + '\n\n'.join(parts)
    if path in ('/api/chat', '/v1/chat/completions'):
        msgs = body.get('messages')
        if not isinstance(msgs, list):
            raise SkillError('"messages" is required')
        if msgs and isinstance(msgs[0], dict) and msgs[0].get('role') in ('system', 'developer'):
            head = {**msgs[0], 'content': (_text(msgs[0].get('content')) + '\n\n' + text).strip()}
            body['messages'] = [head] + msgs[1:]
        else:
            body['messages'] = [{'role': 'system', 'content': text}] + msgs
    elif path == '/v1/messages':
        old = body.get('system')
        body['system'] = old + [{'type': 'text', 'text': text}] if isinstance(old, list) else ((old + '\n\n') if old else '') + text
    elif path == '/api/generate':
        body['system'] = ((body['system'] + '\n\n') if body.get('system') else '') + text
    else:
        raise SkillError(f'{path} has no system text: skills work with chat requests')
    return active


def header(active):
    return ', '.join(f'{a["name"]}@{re.sub(r"[^A-Za-z0-9._-]", "", a["version"])[:32]}' for a in active)
