"""Compare reconstructed source and model-input files with the archived hashes."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, default=ROOT)
    args = p.parse_args()
    archived = json.loads((ROOT/'published_results/dataset/manifest.json').read_text())
    data = args.project/'data'
    checks = [(data/'raw'/s['name'], s['sha256']) for s in archived['sources']]
    checks += [(data/name, value) for name, value in archived['files'].items()]
    failed = False
    for path, expected in checks:
        actual = digest(path) if path.is_file() else None
        ok = actual == expected
        print(f'{"OK" if ok else "MISSING" if actual is None else "DIFFERENT"}: {path.name}')
        failed |= not ok
    # The physical database and full manifest can legitimately differ after a rebuild.
    print('The original database was compacted; binary warehouse identity is not required for input equality.')
    if failed:
        raise SystemExit('At least one source or model-input file differs from the original experiment.')
    print('Original source archives and all model-input files match.')


if __name__ == '__main__':
    main()
