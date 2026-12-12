"""New, read-only release utility: verify folder counts and exact file overlap.
Not the original removal script. Does not move, delete or repartition images.
"""
import hashlib
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset' / '8. PHTI Median3x3 Processed'
EXPECTED = {'train': {'female': 12680, 'male': 12578},
            'val': {'female': 2704, 'male': 2708},
            'test': {'female': 2685, 'male': 2727}}
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp'}

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    hashes, counts = {}, {}
    for split, expected in EXPECTED.items():
        base = DATA / split
        if not base.is_dir():
            raise FileNotFoundError(base)
        classes = {p.name.lower(): p for p in base.iterdir() if p.is_dir()}
        if set(classes) != set(expected):
            raise ValueError(f'Unexpected classes in {split}: {list(classes)}')
        counts[split] = {}; hashes[split] = Counter()
        for cls, folder in classes.items():
            files = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
            counts[split][cls] = len(files)
            for path in files:
                hashes[split][digest(path)] += 1
    overlaps = {f'{a}/{b}': len(hashes[a].keys() & hashes[b].keys())
                for a,b in [('train','val'),('train','test'),('val','test')]}
    ok = counts == EXPECTED and not any(overlaps.values())
    print(json.dumps({'counts': counts, 'expected': EXPECTED,
                      'shared_unique_sha256_counts': overlaps,
                      'status': 'PASS' if ok else 'REVIEW_REQUIRED',
                      'note': 'Exact byte matches only; no claim of writer independence, metadata correctness or absence of near duplicates.'}, indent=2))
    return 0 if ok else 1

if __name__ == '__main__':
    raise SystemExit(main())
