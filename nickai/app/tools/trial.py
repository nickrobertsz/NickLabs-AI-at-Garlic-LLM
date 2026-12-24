#!/usr/bin/env python3
"""Send a trial build to a console running the C10 loader package, test it, keep it or go back. Nothing here needs a person at the console.

  trial.py HOST status
  trial.py HOST deploy EBOOT --name NAME --build BUILD [--confirm-s 900] [--expect good|rejected] [--ftp-port 2121 --api-port 11434]
  trial.py HOST rollback

deploy: upload to a temporary name, read it back, rename, activate, wait for the build, load the model, check answers, then confirm.
A build that fails any check is never confirmed and is rolled back. A build already recorded as failed is not sent again (by hash).
"""
import argparse, ftplib, hashlib, io, json, pathlib, sys, time, urllib.error, urllib.request
STATE = pathlib.Path.home() / '.local/state/nicklabs-ps4-native/trials.jsonl'
SLOTS = '/data/nicklabs-native/slots'
CHECKS = (('What is 17*23? Reply with only the number.', '391'), ('Reply with only the capital city of France.', 'Paris'))

class Console:
    def __init__(self, a): self.a = a; self.base = f'http://{a.host}:{a.api_port}'
    def call(self, path, body=None, timeout=10):
        r = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(r, timeout=timeout) as x: return x.status, json.load(x)
        except urllib.error.HTTPError as e:
            try: return e.code, json.load(e)
            except ValueError: return e.code, {}
    def slot(self):
        try: s, b = self.call('/native/slot')
        except (OSError, ValueError): return None
        return b if s == 200 else {'unsupported': s}
    def until(self, what, cond, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            s = self.slot()
            if s and cond(s): return s
            time.sleep(self.a.poll)
        raise RuntimeError(f'timed out after {seconds}s waiting for {what}; last: {self.slot()}')

def record(**kw):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with STATE.open('a') as f: f.write(json.dumps({'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'), **kw}) + '\n')
    print(json.dumps(kw))
def failed_before(sha):
    return STATE.exists() and any(json.loads(l).get('sha256') == sha and json.loads(l).get('result') == 'failed' and "'busy'" not in json.loads(l).get('why', '') for l in STATE.read_text().splitlines())

def upload(a, data):
    f = ftplib.FTP(); f.connect(a.host, a.ftp_port, timeout=20); f.login()
    d = f'{SLOTS}/{a.name}'
    for p in (SLOTS, d):
        try: f.mkd(p)
        except ftplib.error_perm: pass
        try: f.sendcmd('SITE CHMOD 777 ' + p)
        except ftplib.error_perm: pass
    tmp, dest = d + '/eboot.part', d + '/eboot.bin'
    f.storbinary('STOR ' + tmp, io.BytesIO(data), blocksize=1 << 18)
    h = hashlib.sha256(); f.retrbinary('RETR ' + tmp, h.update, blocksize=1 << 18)
    if h.digest() != hashlib.sha256(data).digest(): raise RuntimeError('upload read-back differs')
    try: f.delete(dest)
    except ftplib.error_perm: pass
    f.rename(tmp, dest)
    try: f.sendcmd('SITE CHMOD 777 ' + dest)
    except ftplib.error_perm: pass
    f.quit()

def verify(c):
    end = time.monotonic() + c.a.model_s
    while True:
        try: ok = c.call('/native/health')[1].get('loaded')
        except (OSError, ValueError): ok = None
        if ok: break
        if time.monotonic() > end: raise RuntimeError('no model became ready')
        time.sleep(c.a.poll)
    for q, want in CHECKS:
        s, b = c.call('/v1/chat/completions', {'model': ok, 'temperature': 0, 'max_tokens': 40, 'messages': [{'role': 'user', 'content': q}]}, 120)
        got = b['choices'][0]['message']['content'] if s == 200 else f'HTTP {s}'
        if want not in got: raise RuntimeError(f'wrong answer: {got[:80]!r}, expected {want}')

def deploy(c):
    a = c.a; data = pathlib.Path(a.eboot).read_bytes(); sha = hashlib.sha256(data).hexdigest(); info = dict(host=a.host, name=a.name, build=a.build, sha256=sha)
    if failed_before(sha) and not a.again: print('this exact build already failed; fix it first (or --again)'); return 3
    s = c.slot()
    if not s or 'unsupported' in s: print('the console does not run the loader package:', s); return 4
    if s['running'] == 'slot' and (s['slot'] or {}).get('name') == a.name: print('refusing to overwrite the build that is running; use another --name'); return 5
    upload(a, data)
    end = time.monotonic() + a.model_s
    while True:   # a console that is loading its model or answering someone is not interrupted: it is asked again
        code, r = c.call('/native/slot', {'action': 'activate', 'name': a.name, 'build': a.build, 'sha256': sha, 'bytes': len(data), 'confirm_s': a.confirm_s})
        if r.get('code') != 'busy': break
        if time.monotonic() > end: record(**info, result='busy', why='the console was in use the whole time; nothing was changed'); return 6
        time.sleep(a.poll)
    if code != 202: record(**info, result='failed', why=f'refused: {r}'); return 0 if a.expect == 'rejected' else 1
    mine = lambda x: (x.get('slot') or {}).get('sha256') == sha
    try:
        x = c.until('the trial build', lambda x: mine(x) and (x['slot']['state'] == 'failed' or x['build'] == a.build), 180)   # by build name: the build before it may be a kept slot too
        if x['slot']['state'] == 'failed': raise RuntimeError('rejected by the loader: ' + x['slot'].get('reason', '?'))
        if a.expect == 'rejected':
            x = c.until('the loader to reject it', lambda x: mine(x) and x['slot']['state'] == 'failed' and x['running'] == 'package', a.confirm_s + 300)
            raise RuntimeError('rejected by the loader: ' + x['slot'].get('reason', '?'))
        verify(c)
        x = c.slot()
        if not x or x['build'] != a.build: raise RuntimeError('the trial build stopped during the checks')
        code, r = c.call('/native/slot', {'action': 'confirm'})
        if code != 200: raise RuntimeError(f'confirm refused: {r}')
        record(**info, result='good'); return 1 if a.expect == 'rejected' else 0
    except (RuntimeError, OSError, ValueError, KeyError) as e:
        why = str(e); s = None
        for _ in range(30):   # it may be restarting just now
            s = c.slot()
            if s: break
            time.sleep(a.poll)
        if s and s.get('running') == 'slot': c.call('/native/slot', {'action': 'rollback', 'reason': why[:200], 'force': True})
        try: c.until('the package', lambda x: x['running'] == 'package', 180 if s else a.confirm_s + 180); back = True
        except RuntimeError: back = False
        record(**info, result='failed', why=why, package_running=back)
        return 0 if a.expect == 'rejected' and back else (1 if back else 2)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('host'); p.add_argument('cmd', choices=('status', 'deploy', 'rollback')); p.add_argument('eboot', nargs='?')
    p.add_argument('--name'); p.add_argument('--build'); p.add_argument('--confirm-s', type=int, default=900); p.add_argument('--expect', choices=('good', 'rejected'), default='good')
    p.add_argument('--ftp-port', type=int, default=2121); p.add_argument('--api-port', type=int, default=11434); p.add_argument('--again', action='store_true'); p.add_argument('--poll', type=float, default=2); p.add_argument('--model-s', type=int, default=400)
    a = p.parse_args(); c = Console(a)
    if a.cmd == 'status': print(json.dumps(c.slot(), indent=1)); return 0
    if a.cmd == 'rollback': print(c.call('/native/slot', {'action': 'rollback'})); return 0
    if not (a.eboot and a.name and a.build): p.error('deploy needs EBOOT, --name and --build')
    return deploy(c)
if __name__ == '__main__': sys.exit(main())
