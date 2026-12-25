"""C10 trial slots with REAL process replacement on the host: package, good trial, corrupt, crash, hang, unconfirmed, instant death.
Env: SLOT_PKG, SLOT_GOOD, SLOT_CRASH, SLOT_HANG (binaries of main.cpp + mock engine, see tools/test_slot.sh)."""
import hashlib, json, os, shutil, subprocess, sys, tempfile, time, unittest, urllib.request, urllib.error
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixtures import free_port, wait_until
PKG, GOOD, CRASH, HANG = (os.environ[k] for k in ('SLOT_PKG', 'SLOT_GOOD', 'SLOT_CRASH', 'SLOT_HANG'))
class Slot(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.port = free_port(); self.p = None
        json.dump({'port': self.port, 'model_dirs': [], 'autoload': False, 'allow_release_restart': True, 'setting_of_a_newer_version': 1}, open(self.d + '/config.json', 'w'))
        json.dump([], open(self.d + '/trusted.json', 'w')); self.launch()
    def tearDown(self): self.p.kill(); self.p.wait(); shutil.rmtree(self.d)
    def launch(self):
        e = {**os.environ, 'NATIVE_DATA_DIR': self.d, 'NATIVE_TRUSTED': self.d + '/trusted.json', 'NATIVE_HOST_APP0': PKG, 'NATIVE_SLOT_POLL_MS': '100', 'NATIVE_FAULT_MS': '1500'}
        self.p = subprocess.Popen([PKG], env=e, stdout=subprocess.DEVNULL, stderr=open(self.d + '/err', 'a')); self.wait('package')
    def call(self, body=None):
        r = urllib.request.Request(f'http://127.0.0.1:{self.port}/native/slot', data=json.dumps(body).encode() if body else None, headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(r, timeout=5) as x: return x.status, json.load(x)
        except urllib.error.HTTPError as e: return e.code, json.load(e)
    def running(self):
        try: return self.call()[1]['running']
        except (OSError, ValueError): return None
    def wait(self, what, t=20): wait_until(lambda: self.running() == what, t, 0.05, what)
    def stage(self, src, build, name='trial-1', **kw):
        os.makedirs(f'{self.d}/slots/{name}', exist_ok=True); f = f'{self.d}/slots/{name}/eboot.bin'; shutil.copy(src, f); b = open(f, 'rb').read()
        return {'action': 'activate', 'name': name, 'build': build, 'sha256': hashlib.sha256(b).hexdigest(), 'bytes': len(b), **kw}
    def slot(self): return json.load(open(self.d + '/slot.json'))
    def log(self): return open(self.d + '/err').read()
    def test_good_confirm_survives_restart_then_rollback(self):
        s, b = self.call(self.stage(GOOD, 'trial-good')); self.assertEqual(s, 202, b); self.wait('slot'); self.assertEqual(self.slot()['attempts'], 1)
        self.assertEqual(self.call({'action': 'confirm'})[0], 200); self.assertEqual(self.slot()['state'], 'good')
        e = {**os.environ, 'NATIVE_DATA_DIR': self.d, 'NATIVE_TRUSTED': self.d + '/trusted.json', 'NATIVE_HOST_APP0': PKG, 'NATIVE_SLOT_POLL_MS': '100', 'NATIVE_SLOT_SETTLED_MS': '400'}
        for _ in range(5):   # more restarts than max_attempts: a build that keeps running is never used up
            self.p.kill(); self.p.wait()
            self.p = subprocess.Popen([PKG], env=e, stderr=subprocess.DEVNULL); self.wait('slot'); wait_until(lambda: self.slot()['attempts'] == 0, 10, 0.1, 'count reset')
        self.assertEqual(self.call({'action': 'rollback'})[0], 202); self.wait('package'); self.assertEqual(self.slot()['state'], 'failed')
    def test_asked_restarts_never_use_up_a_kept_build(self):
        self.assertEqual(self.call(self.stage(GOOD, 'trial-good'))[0], 202); self.wait('slot'); self.assertEqual(self.call({'action': 'confirm'})[0], 200)
        for i in range(5):
            r = urllib.request.Request(f'http://127.0.0.1:{self.port}/native/unload', data=b'{"release": true}', headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(r, timeout=5) as x: self.assertEqual(x.status, 202)
            n = self.log().count('running slot trial-1'); wait_until(lambda: self.log().count('running slot trial-1') > n, 20, 0.05, f'restart {i}'); self.wait('slot'); self.assertEqual(self.slot()['state'], 'good')
    def test_saved_settings_stay_readable_for_the_package(self):
        def post(b):
            r = urllib.request.Request(f'http://127.0.0.1:{self.port}/native/config', data=json.dumps(b).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(r, timeout=5) as x: return json.load(x)['config']
        self.assertTrue(post({'margin_mb': 100})['allow_release_restart']); f = json.load(open(self.d + '/config.local.json')); self.assertEqual(f['margin_mb'], 100)
        for k in ('screen', 'screen_mb', 'default_loops', 'state_copies', 'setting_of_a_newer_version'): self.assertNotIn(k, f)
        post({'screen': False}); self.assertIs(json.load(open(self.d + '/config.local.json'))['screen'], False)
    def test_corrupt_refused_without_restart(self):
        b = self.stage(GOOD, 'trial-good'); open(f'{self.d}/slots/trial-1/eboot.bin', 'r+b').write(b'XXXX')
        s, r = self.call(b); self.assertEqual(s, 422, r); self.assertIn('hash', r['error']); time.sleep(2); self.assertEqual(self.running(), 'package'); self.assertFalse(os.path.exists(self.d + '/slot.json'))
    def test_truncated_and_bad_names_refused(self):
        b = self.stage(GOOD, 'trial-good'); os.truncate(f'{self.d}/slots/trial-1/eboot.bin', 1000); self.assertEqual(self.call(b)[0], 422)
        for n in ('../x', '', '.x', 'a/b', 'A'): self.assertEqual(self.call({**b, 'name': n})[0], 400, n)
    def test_crash_returns_to_package_and_is_rejected(self):
        self.assertEqual(self.call(self.stage(CRASH, 'trial-crash'))[0], 202); wait_until(lambda: self.slot()['state'] == 'failed' and self.running() == 'package', 40, 0.1, 'rejected')
        self.assertEqual(self.slot()['attempts'], 2); self.assertEqual(self.log().count('deliberate test crash'), 2)
    def test_hang_and_unconfirmed_time_out(self):
        for src, build in ((HANG, 'trial-hang'), (GOOD, 'trial-good')):
            self.assertEqual(self.call(self.stage(src, build, confirm_s=2))[0], 202); wait_until(lambda: self.slot()['state'] == 'failed' and self.running() == 'package', 30, 0.1, build); self.assertEqual(self.slot()['reason'], 'not confirmed in time')
    def test_instant_death_is_bounded_across_manual_starts(self):
        s, _ = self.call(self.stage('/usr/bin/false', 'dead')); self.assertEqual(s, 202); self.p.wait(15)     # nothing left to recover by itself: the app closed
        e = {**os.environ, 'NATIVE_DATA_DIR': self.d, 'NATIVE_TRUSTED': self.d + '/trusted.json', 'NATIVE_HOST_APP0': PKG}
        subprocess.run([PKG], env=e, stderr=subprocess.DEVNULL, timeout=15); self.launch(); self.assertEqual(self.slot()['state'], 'failed')
    def test_garbage_slot_file_is_ignored(self):
        self.p.kill(); self.p.wait(); open(self.d + '/slot.json', 'w').write('{"name": 5'); self.launch()
if __name__ == '__main__': unittest.main(verbosity=2)
