"""CursiveXAI-GP step 3: resumable handwriting foreground masks on CPU.
Run --limit 10 for a pilot distributed across the remaining dataset; then
run without --limit. Original images and previous results are not modified.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import logging
import sqlite3

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if ROOT.name.lower() == 'scripts':
    ROOT = ROOT.parent
TEST = ROOT / 'dataset' / '8. PHTI Median3x3 Processed' / 'test'
VER = ROOT / 'results' / '01_model_verification'
OUT = ROOT / 'results' / '03_foreground_masks'
MASKS = ROOT / 'foreground_masks' / 'otsu'
PREVIEWS = ROOT / 'visualizations' / 'foreground_mask_previews'
H, W = 237, 1263
EXPECTED = {'female': 2685, 'male': 2727}


def save_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def make_mask(gray):
    """Dark ink on light background; mask 255 = foreground, 0 = background."""
    if gray.shape != (H, W) or gray.dtype != np.uint8:
        raise ValueError(f'Unexpected grayscale image: {gray.shape}, {gray.dtype}')
    threshold, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # Uniform images carry no spatial contrast. Flag them instead of inventing ink.
    if gray.min() == gray.max():
        mask[:] = 0
        flag = 'uniform_image'
    elif not mask.any():
        flag = 'empty_mask'
    elif np.all(mask == 255):
        flag = 'full_mask'
    else:
        flag = 'ok'
    return float(threshold), mask, flag


def save_png(path, array):
    tmp = path.with_suffix('.tmp.png')
    if not cv2.imwrite(str(tmp), array):
        raise IOError(f'Could not write {tmp}')
    tmp.replace(path)


def export(conn, total):
    cursor = conn.execute('SELECT * FROM masks ORDER BY sample_index')
    tmp = OUT / 'foreground_mask_index.csv.tmp'
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([c[0] for c in cursor.description])
        writer.writerows(cursor)
    tmp.replace(OUT / 'foreground_mask_index.csv')
    count = conn.execute('SELECT COUNT(*) FROM masks').fetchone()[0]
    flags = dict(conn.execute('SELECT quality_flag, COUNT(*) FROM masks GROUP BY quality_flag'))
    result = {'status': 'COMPLETE' if count == total else 'PARTIAL',
              'completed': count, 'remaining': total - count, 'total': total,
              'quality_flags': flags, 'method': 'Otsu inverse binary threshold',
              'mask_encoding': {'foreground': 255, 'background': 0},
              'shape': [H, W], 'dtype': 'uint8', 'device': 'cpu',
              'note': 'Occupancy and span are geometric proxies, not measures of discriminative handwriting information. Flagged masks require review.'}
    save_json(OUT / 'mask_summary.json', result)
    return result


def main():
    from torchvision import datasets, transforms
    import torchvision
    import PIL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=None, help='Maximum new masks this run; omit for all remaining images.')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    for folder in (OUT, MASKS, PREVIEWS, ROOT/'logs'):
        folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(ROOT/'logs'/'03_generate_foreground_masks.log', encoding='utf-8'), logging.StreamHandler()])
    previous = json.loads((VER/'configuration.json').read_text(encoding='utf-8'))
    # ImageFolder and the same PIL resize/grayscale operations used in steps 1/2.
    ds = datasets.ImageFolder(TEST)
    counts = {name.lower(): ds.targets.count(idx) for name, idx in ds.class_to_idx.items()}
    if counts != EXPECTED or ds.class_to_idx != previous.get('class_mapping', previous.get('class_to_idx')):
        raise RuntimeError(f'Test set count or mapping changed: {counts}, {ds.class_to_idx}')
    if (previous['image_height'], previous['image_width']) != (H, W):
        raise RuntimeError('Unexpected step-1 input dimensions.')
    manifest = hashlib.sha256()
    for path, label in ds.samples:
        p = Path(path); st = p.stat()
        manifest.update(json.dumps([p.relative_to(TEST).as_posix(), label, st.st_size, st.st_mtime_ns]).encode())
    if manifest.hexdigest() != previous['dataset_manifest_sha256']:
        raise RuntimeError('Dataset changed since step 1. Do not mix experiments.')
    cfg = {'dataset_manifest_sha256': manifest.hexdigest(), 'class_to_idx': ds.class_to_idx,
           'shape': [H,W], 'method': 'Otsu inverse binary threshold', 'foreground_value':255,
           'resize':'torchvision Resize bilinear then Grayscale(1)', 'uniform_image_policy':'empty and flagged',
           'opencv':cv2.__version__, 'pillow':PIL.__version__, 'torchvision':str(torchvision.__version__)}
    cfg_path, db = OUT/'configuration.json', OUT/'masks.sqlite3'
    if cfg_path.exists():
        if json.loads(cfg_path.read_text(encoding='utf-8')) != cfg:
            raise RuntimeError('Mask configuration changed. Archive prior masks/results first.')
    elif db.exists() or any(MASKS.glob('*.png')):
        raise RuntimeError('Existing masks lack configuration. Archive before starting.')
    else:
        save_json(cfg_path, cfg)
    gray_transform = transforms.Compose([transforms.Resize((H,W)), transforms.Grayscale(num_output_channels=1)])
    with sqlite3.connect(db) as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS masks (
            sample_index INTEGER PRIMARY KEY, image_path TEXT NOT NULL, true_label INTEGER NOT NULL,
            true_class TEXT NOT NULL, mask_path TEXT NOT NULL, otsu_threshold REAL NOT NULL,
            foreground_pixels INTEGER NOT NULL, handwriting_occupancy REAL NOT NULL,
            handwriting_span REAL, quality_flag TEXT NOT NULL)''')
        conn.commit()
        done = set()
        for i, mask_path in conn.execute('SELECT sample_index, mask_path FROM masks'):
            if not 0 <= i < len(ds) or not (ROOT/mask_path).is_file():
                raise RuntimeError(f'Missing mask or invalid index: {i}, {mask_path}')
            done.add(i)
        pending = [i for i in range(len(ds)) if i not in done]
        if args.limit is not None and len(pending) > args.limit:
            # Even spacing across ImageFolder's sorted sample order avoids a first-class-only pilot.
            pending = [pending[j] for j in np.linspace(0,len(pending)-1,args.limit,dtype=int)]
        preview_ids = set(pending if args.limit is not None and args.limit <= 20 else [])
        if args.limit is None and pending:
            preview_ids.update(pending[j] for j in np.linspace(0,len(pending)-1,min(10,len(pending)),dtype=int))
        try:
            for i in tqdm(pending, desc='Foreground masks (CPU)', unit='image'):
                path, label = ds.samples[i]
                # ImageFolder's default loader converts input to RGB before transforms.
                with Image.open(path) as source:
                    gray = np.asarray(gray_transform(source.convert('RGB')), dtype=np.uint8)
                threshold, mask, flag = make_mask(gray)
                ink = mask > 0
                pixels = int(ink.sum())
                columns = np.flatnonzero(ink.any(axis=0))
                span = float((columns[-1]-columns[0]+1)/W) if columns.size else None
                dst = MASKS/f'{i:06d}.png'
                save_png(dst, mask)
                if i in preview_ids or flag != 'ok':
                    # Side-by-side in a vertical stack: original grayscale, then white ink on black.
                    preview = np.vstack([gray, np.full((8,W),128,dtype=np.uint8), mask])
                    save_png(PREVIEWS/f'{i:06d}_{ds.classes[label]}_{flag}.png', preview)
                conn.execute('INSERT INTO masks VALUES (?,?,?,?,?,?,?,?,?,?)',
                             (i,Path(path).relative_to(TEST).as_posix(),label,ds.classes[label],
                              dst.relative_to(ROOT).as_posix(),threshold,pixels,pixels/(H*W),span,flag))
                conn.commit()
        finally:
            result = export(conn,len(ds))
        print(json.dumps(result,indent=2))
        print('Preview folder:',PREVIEWS)
        print('Results folder:',OUT)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted. Completed masks are preserved; rerun to resume.')
        raise SystemExit(130)
    except Exception:
        logging.exception('Foreground mask extraction failed.')
        raise
