"""Dataset fingerprints and atomic metadata writes."""
import hashlib
import json
import os
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def dataset_id(data):
    data = Path(data)
    manifest = json.loads((data / 'manifest.json').read_text())
    for name, digest in manifest['files'].items():
        if sha256(data / name) != digest:
            raise RuntimeError(f'Dataset integrity check failed: {name}')
    return sha256(data / 'manifest.json')
