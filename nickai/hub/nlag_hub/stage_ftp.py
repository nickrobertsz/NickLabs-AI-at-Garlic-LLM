"""Verified, resumable publication of a partition to the native app's FTP tree."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import ftplib
import hashlib
import io
import json
from pathlib import Path

from . import ftp
from .partition import encode

MAX_WORKERS = 16
LOCAL_CONFIG = ftp.DATA + '/config.local.json'


def remote_sha(conn, path):
    digest = hashlib.sha256()
    conn.retrbinary('RETR ' + path, digest.update, ftp.BLOCK)
    return digest.hexdigest()


def publish(conn, src, dest, size, digest, on_block=None):
    """Publish only after read-back, retaining a resumable temp file on disconnect."""
    if ftp.remote_size(conn, dest) == size and remote_sha(conn, dest) == digest:
        return 'skipped'
    temp = dest + '.' + digest[:16] + '.part'
    have = ftp.remote_size(conn, temp) or 0
    if 0 < have < size:
        src.seek(have)
        try:
            conn.storbinary('STOR ' + temp, src, ftp.BLOCK, callback=on_block, rest=have)
        except ftplib.error_perm:
            # Some FTP implementations do not support REST on STOR.
            have = 0
    if not have or have > size:
        src.seek(0)
        conn.storbinary('STOR ' + temp, src, ftp.BLOCK, callback=on_block)
    if remote_sha(conn, temp) != digest:
        if not have:
            raise IOError(f'SHA-256 mismatch for {dest}')
        # A retained prefix may be corrupt. Repair once from byte zero.
        src.seek(0)
        conn.storbinary('STOR ' + temp, src, ftp.BLOCK, callback=on_block)
        if remote_sha(conn, temp) != digest:
            raise IOError(f'SHA-256 mismatch for {dest}')
    ftp.chmod(conn, temp)
    conn.rename(temp, dest)
    return 'published'


def read_json(conn, path, default):
    try:
        return json.loads(ftp.download_bytes(conn, path))
    except ftplib.error_perm as exc:
        if str(exc).startswith('550'):
            directory, _, name = path.rpartition('/')
            if name not in {p.rsplit('/', 1)[-1] for p in conn.nlst(directory)}:
                return default
        raise


def publish_json(conn, path, data):
    raw = encode(data)
    return publish(conn, io.BytesIO(raw), path, len(raw), hashlib.sha256(raw).hexdigest())


def stage_console(console, folder):
    raw = (folder / 'bundle.json').read_bytes()
    manifest = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    stage = manifest['stage']
    # Immutable directories keep the previous bundle usable until registration.
    remote = ftp.DATA + '/stages/' + digest[:24]
    files = dict(manifest['files'])
    files['bundle.json'] = dict(bytes=len(raw), sha256=digest)
    results = {}
    sent = 0

    def count(block):
        nonlocal sent
        sent += len(block)

    with closing(ftp.connect(console)) as conn:
        ftp.ensure_dir(conn, remote)
        for name, info in files.items():
            if name != Path(name).name or any(c in name for c in '\r\n\\') or name in ('', '.', '..'):
                raise ValueError('invalid partition filename')
            with (folder / name).open('rb') as src:
                results[name] = publish(conn, src, remote + '/' + name, info['bytes'], info['sha256'], count)
    return {'remote': remote, 'files': results, 'uploaded_bytes': sent, 'sha256': digest, 'stage': stage}


def activate_console(console, receipt, *, automatic=False):
    remote, digest, stage = receipt['remote'], receipt['sha256'], receipt['stage']
    with closing(ftp.connect(console)) as conn:
        # Recheck the exact manifest before pinning and exposing the directory.
        if remote_sha(conn, remote + '/bundle.json') != digest:
            raise IOError('remote manifest changed since staging')
        pins = read_json(conn, ftp.TRUST_EXTRA, [])
        if isinstance(pins, dict):
            pins = [pins]
        pin = {'stage_manifest': digest}
        if not isinstance(pins, list):
            raise ValueError('invalid remote trusted-extra.json')
        if pin not in pins:
            publish_json(conn, ftp.TRUST_EXTRA, [*pins, pin])
        registry = read_json(conn, ftp.MODELS_JSON, {'bundles': []})
        bundles = registry['bundles']
        if not isinstance(bundles, list):
            raise ValueError('invalid remote models.json')
        if remote not in bundles:
            publish_json(conn, ftp.MODELS_JSON, {**registry, 'bundles': [remote, *bundles]})
        cfg = read_json(conn, LOCAL_CONFIG, {})
        # The E3 app reads the selected directory first on its next launch.
        # Preserve additional directories and existing operator settings.
        base = read_json(conn, ftp.DATA + '/config.json', {})
        dirs = cfg.get('model_dirs', base.get('model_dirs', [ftp.DATA + '/models', '/data/nicklabs-worker/9b']))
        state_path = ftp.DATA + '/state.json'
        state = read_json(conn, state_path, {})
        if state.get('desired_model') != stage['model_id']:
            publish_json(conn, state_path, {**state, 'desired_model': stage['model_id']})
        changes = dict(role='stage', autoload=True, l0=stage['l0'], l1=stage['l1'], default_model=stage['model_id'],
                       model_dirs=[remote, *(d for d in dirs if d != remote)],
                       default_num_ctx=stage['planner']['context'])
        if automatic:
            # Dynamic routing supplies the peers for each inference.
            changes.update(upstream='', downstream='')
        publish_json(conn, LOCAL_CONFIG, {**cfg, **changes})


def parallel(operation, consoles, items):
    if not consoles or len(consoles) != len(items):
        raise ValueError('one partition per console is required')
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(consoles))) as pool:
        return list(pool.map(operation, consoles, items))


def make_room(conn, target, free_bytes, victims):
    """Evict only catalogued, inactive partitions, oldest use first.

    Count missing destination files and temporary space for atomic replacement.
    A verified partial upload consumes only its missing tail on a normal resume.
    """
    def remote(part):
        return ftp.DATA + '/stages/' + part.digest[:24]

    def files(part):
        manifest = json.loads((part.folder / 'bundle.json').read_bytes())
        return {**manifest['files'], 'bundle.json': dict(
            sha256=part.digest, bytes=(part.folder / 'bundle.json').stat().st_size)}

    need = 0
    for name, info in files(target).items():
        path = remote(target) + '/' + name
        size, sha = info['bytes'], info['sha256']
        if ftp.remote_size(conn, path) == size and remote_sha(conn, path) == sha:
            continue
        have = ftp.remote_size(conn, path + '.' + sha[:16] + '.part') or 0
        need += max(0, size - have)
    if free_bytes >= need:
        return
    usable = []
    cfg = read_json(conn, LOCAL_CONFIG, {})
    selected = cfg.get('model_dirs', [])[:1] if cfg.get('autoload', True) else []
    for part in victims:
        directory = remote(part)
        payload = files(part)
        if directory in selected or part.digest == target.digest:
            continue
        if ftp.remote_size(conn, directory + '/bundle.json') is None:
            continue
        if remote_sha(conn, directory + '/bundle.json') != part.digest:
            continue
        names = {p.rsplit('/', 1)[-1] for p in conn.nlst(directory)}
        conn.voidcmd('TYPE I')  # NLST switches the connection to ASCII.
        if not names.issubset(payload.keys()):
            continue
        size = sum(ftp.remote_size(conn, directory + '/' + name) or 0 for name in names)
        usable.append((directory, names, part.digest))
        free_bytes += size
        if free_bytes >= need:
            break
    if free_bytes < need:
        raise OSError('insufficient worker disk after reclaiming inactive partitions')
    for directory, payload, sha in usable:
        # Keep the manifest until the last payload is gone. A retry can finish
        # a partial eviction from its pinned manifest and remaining known files.
        for name in sorted(payload - {'bundle.json'}):
            conn.delete(directory + '/' + name)
        conn.delete(directory + '/bundle.json')
        conn.rmd(directory)
        registry = read_json(conn, ftp.MODELS_JSON, {'bundles': []})
        registry['bundles'] = [p for p in registry['bundles'] if p != directory]
        publish_json(conn, ftp.MODELS_JSON, registry)
        cfg = read_json(conn, LOCAL_CONFIG, {})
        if directory in cfg.get('model_dirs', []):
            cfg['model_dirs'].remove(directory)
            publish_json(conn, LOCAL_CONFIG, cfg)
        pins = read_json(conn, ftp.TRUST_EXTRA, [])
        pins = [pins] if isinstance(pins, dict) else pins
        publish_json(conn, ftp.TRUST_EXTRA, [p for p in pins if p != {'stage_manifest': sha}])
