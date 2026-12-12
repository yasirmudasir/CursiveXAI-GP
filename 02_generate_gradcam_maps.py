"""CursiveXAI-GP, step 2: resumable CPU Grad-CAM++ extraction.
Run from the project root (or scripts/). Start with --limit 10, then run
without --limit to finish. No training or changes to the original images.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import platform
import sqlite3
from collections import Counter

import numpy as np
import torch
import torchvision
from torch import nn
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if ROOT.name.lower() == 'scripts':
    ROOT = ROOT.parent
TEST = ROOT / 'dataset' / '8. PHTI Median3x3 Processed' / 'test'
CKPT = ROOT / 'models' / 'best_model.pth'
VER = ROOT / 'results' / '01_model_verification'
OUT = ROOT / 'results' / '02_gradcam_maps'
MAPS = ROOT / 'activation_maps' / 'gradcamplusplus'
H, W = 237, 1263
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SEED = 42
# Reproduce the original Grad-CAM++ settings, not the training augmentation.
EIGEN_SMOOTH = True
AUG_SMOOTH = False
EXPECTED_COUNTS = {'female': 2685, 'male': 2727}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def load_model():
    # The checkpoint used in verification must be a trusted local state dict.
    raw = torch.load(CKPT, map_location='cpu', weights_only=True)
    state = raw
    if isinstance(raw, dict):
        for key in ('model_state_dict', 'state_dict', 'model', 'model_state', 'model_weights', 'net'):
            if isinstance(raw.get(key), dict):
                state = raw[key]
                break
    if not isinstance(state, dict) or not state or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise ValueError('Checkpoint is not a recognized state dictionary. Use the same loader as your verification script.')
    cleaned = {}
    for key, value in state.items():
        while key.startswith(('module.', 'model.', '_orig_mod.')):
            key = key.split('.', 1)[1]
        if key in cleaned:
            raise ValueError('Duplicate checkpoint key: ' + key)
        cleaned[key] = value
    if 'classifier.1.weight' not in cleaned or tuple(cleaned['classifier.1.weight'].shape) != (2, 1280):
        raise ValueError('Expected the verified two-output EfficientNet-B0 model.')
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(1280, 2)
    model.load_state_dict(cleaned, strict=True)
    return model.cpu().eval()


def read_predictions(ds, summary):
    # Accept both the inline and downloadable step-1 CSV formats.
    pred = {}
    with (VER / 'test_predictions.csv').open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            i = int(row['sample_index'])
            if i in pred or not 0 <= i < len(ds):
                raise ValueError(f'Invalid or repeated prediction index: {i}')
            rel = row.get('relative_path') or row.get('image_path')
            true = int(row['true_index'] if 'true_index' in row else row['true_label'])
            target = int(row['predicted_index'] if 'predicted_index' in row else row['predicted_label'])
            confidence = float(row['confidence'])
            path, label = ds.samples[i]
            if rel != Path(path).relative_to(TEST).as_posix() or true != label or target not in (0, 1):
                raise ValueError(f'Prediction record does not match test sample {i}.')
            if not np.isfinite(confidence) or not 0.5 <= confidence <= 1:
                raise ValueError(f'Invalid confidence for sample {i}.')
            if int(row['correct']) != int(true == target):
                raise ValueError(f'Incorrect correctness flag for sample {i}.')
            pred[i] = (rel, true, target, confidence)
    if len(pred) != len(ds):
        raise ValueError('Step 1 predictions are incomplete.')
    cm = [[0, 0], [0, 0]]
    female = next(v for k, v in ds.class_to_idx.items() if k.lower() == 'female')
    order = {female: 0, 1 - female: 1}
    for _, t, p, _ in pred.values():
        cm[order[t]][order[p]] += 1
    if cm != summary['confusion_matrix'] or summary['test_samples'] != len(ds):
        raise ValueError('Prediction CSV and verification summary disagree.')
    return pred


def export(conn, total):
    cur = conn.execute('SELECT * FROM maps ORDER BY sample_index')
    tmp = OUT / 'activation_map_index.csv.tmp'
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow([d[0] for d in cur.description])
        w.writerows(cur)
    tmp.replace(OUT / 'activation_map_index.csv')
    count, zero = conn.execute('SELECT COUNT(*), COALESCE(SUM(zero_map),0) FROM maps').fetchone()
    json_save(OUT / 'generation_summary.json', {
        'status': 'COMPLETE' if count == total else 'PARTIAL',
        'completed': count, 'total': total, 'remaining': total-count,
        'zero_maps': zero, 'method': 'Grad-CAM++', 'device': 'cpu',
        'target_layer': 'features[-1]', 'target_class': 'predicted class',
        'eigen_smooth': EIGEN_SMOOTH, 'aug_smooth': AUG_SMOOTH,
        'shape': [H, W], 'dtype': 'float32',
        'note': 'Numerical normalized activation maps, not color overlays. Zero maps are retained and flagged.'
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=None, help='Maximum NEW samples to process in this run; omit for all remaining samples.')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    for p in (OUT, MAPS, ROOT/'logs', ROOT/'foreground_masks', ROOT/'visualizations', ROOT/'figures', ROOT/'checkpoints'):
        p.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', handlers=[logging.FileHandler(ROOT/'logs'/'02_generate_gradcam_maps.log', encoding='utf-8'), logging.StreamHandler()])
    for p in (CKPT, TEST, VER/'configuration.json', VER/'verification_summary.json', VER/'test_predictions.csv'):
        if not p.exists():
            raise FileNotFoundError(p)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    prev = json.loads((VER/'configuration.json').read_text(encoding='utf-8'))
    summary = json.loads((VER/'verification_summary.json').read_text(encoding='utf-8'))
    # MISMATCH here means difference from the OLD manuscript reference.
    # We accept a newly measured result, but never mix checkpoints or partitions.
    checkpoint_hash = sha256(CKPT)
    if checkpoint_hash != prev['checkpoint_sha256']:
        raise RuntimeError('best_model.pth differs from the step-1 checkpoint. Verify this model first.')
    tf = transforms.Compose([transforms.Resize((H,W)), transforms.Grayscale(num_output_channels=3), transforms.ToTensor(), transforms.Normalize(MEAN,STD)])
    ds = datasets.ImageFolder(TEST, transform=tf)
    counts = {name.lower(): int(Counter(ds.targets)[idx]) for name, idx in ds.class_to_idx.items()}
    if counts != EXPECTED_COUNTS:
        raise ValueError(f'Test set count mismatch: {counts}')
    if ds.class_to_idx != prev.get('class_mapping', prev.get('class_to_idx')):
        raise RuntimeError('Class mapping changed after verification.')
    if (prev['image_height'], prev['image_width']) != (H,W) or tuple(prev.get('normalization_mean', prev.get('mean', []))) != MEAN or tuple(prev.get('normalization_std', prev.get('std', []))) != STD or not prev.get('grayscale', True):
        raise RuntimeError('Input transformation differs from step 1.')
    manifest = hashlib.sha256()
    for path, label in ds.samples:
        p = Path(path); st = p.stat()
        manifest.update(json.dumps([p.relative_to(TEST).as_posix(), label, st.st_size, st.st_mtime_ns]).encode())
    if manifest.hexdigest() != prev['dataset_manifest_sha256']:
        raise RuntimeError('Test dataset changed after verification. Reverify before XAI.')
    pred = read_predictions(ds, summary)
    model = load_model()
    cfg = {'checkpoint': str(CKPT.relative_to(ROOT)), 'checkpoint_sha256': checkpoint_hash,
           'dataset_manifest_sha256': manifest.hexdigest(), 'predictions_sha256': sha256(VER/'test_predictions.csv'),
           'verification_summary_sha256': sha256(VER/'verification_summary.json'),
           'class_to_idx': ds.class_to_idx, 'input_shape': [H,W], 'mean': list(MEAN), 'std': list(STD),
           'grayscale': True, 'method': 'Grad-CAM++', 'target_layer': 'features[-1]', 'target': 'predicted class',
           'eigen_smooth': EIGEN_SMOOTH, 'aug_smooth': AUG_SMOOTH, 'device': 'cpu', 'seed': SEED,
           'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
           'numpy': str(np.__version__), 'grad_cam': importlib.metadata.version('grad-cam'), 'python': platform.python_version()}
    cp = OUT/'configuration.json'; db = OUT/'maps.sqlite3'
    if cp.exists():
        if json.loads(cp.read_text(encoding='utf-8')) != cfg:
            raise RuntimeError('XAI configuration changed. Archive step-2 results and activation maps before starting another run.')
    elif db.exists() or any(MAPS.glob('*.npy')):
        raise RuntimeError('Existing maps/database have no configuration. Archive them before starting.')
    else:
        json_save(cp, cfg)
    conn = sqlite3.connect(db)
    try:
        conn.execute('CREATE TABLE IF NOT EXISTS maps (sample_index INTEGER PRIMARY KEY, image_path TEXT NOT NULL, true_label INTEGER NOT NULL, predicted_label INTEGER NOT NULL, true_class TEXT NOT NULL, predicted_class TEXT NOT NULL, confidence REAL NOT NULL, cam_confidence REAL NOT NULL, correct INTEGER NOT NULL, map_path TEXT NOT NULL, min_activation REAL NOT NULL, max_activation REAL NOT NULL, zero_map INTEGER NOT NULL)')
        conn.commit()
        done = set()
        for i, map_path in conn.execute('SELECT sample_index, map_path FROM maps'):
            if i not in pred:
                raise RuntimeError(f'Unknown saved sample {i}')
            if not (ROOT/map_path).is_file() or (ROOT/map_path).stat().st_size < H*W*4:
                raise RuntimeError(f'Missing or truncated map {map_path}; restore it before resuming.')
            done.add(i)
        pending = [i for i in range(len(ds)) if i not in done]
        if args.limit is not None:
            pending = pending[:args.limit]
        logging.info('Verified test accuracy %.6f%%; saved maps %d/%d; new maps this run %d', summary['accuracy_percent'], len(done), len(ds), len(pending))
        try:
            with GradCAMPlusPlus(model=model, target_layers=[model.features[-1]]) as cam, tqdm(total=len(pending), desc='Grad-CAM++ (CPU)', unit='image') as bar:
                for i in pending:
                    rel, truth, target, confidence = pred[i]
                    image, label = ds[i]
                    if label != truth:
                        raise ValueError(f'Label mismatch for sample {i}')
                    x = image.unsqueeze(0)
                    # No torch.no_grad(): CAM requires gradients. The target is the verified predicted-class logit.
                    with torch.enable_grad():
                        a = cam(input_tensor=x, targets=[ClassifierOutputTarget(target)], eigen_smooth=EIGEN_SMOOTH, aug_smooth=AUG_SMOOTH)[0]
                    # Use the logits from the same CAM forward pass to cross-check step 1.
                    logits = cam.outputs.detach()
                    probs = logits.softmax(dim=1)[0]
                    cam_target = int(probs.argmax().item())
                    cam_confidence = float(probs[target].item())
                    if cam_target != target or abs(cam_confidence-confidence) > 1e-4:
                        raise RuntimeError(f'Prediction changed for sample {i}: expected {target}/{confidence:.8f}, got {cam_target}/{cam_confidence:.8f}. Investigate before continuing.')
                    a = np.asarray(a, dtype=np.float32)
                    if a.shape != (H,W) or not np.isfinite(a).all() or a.min() < -1e-6 or a.max() > 1+1e-6:
                        raise ValueError(f'Invalid activation map for sample {i}: {a.shape}')
                    a = np.clip(a,0,1)
                    dst = MAPS/f'{i:06d}.npy'
                    tmp = dst.with_suffix('.npy.tmp')
                    with tmp.open('wb') as f:
                        np.save(f,a,allow_pickle=False)
                    tmp.replace(dst)
                    conn.execute('INSERT INTO maps VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)', (i,rel,truth,target,ds.classes[truth],ds.classes[target],confidence,cam_confidence,int(truth==target),dst.relative_to(ROOT).as_posix(),float(a.min()),float(a.max()),int(a.max()==0)))
                    conn.commit()
                    bar.update(1)
        finally:
            export(conn,len(ds))
        print((OUT/'generation_summary.json').read_text(encoding='utf-8'))
    finally:
        conn.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted: completed maps and database records are preserved. Rerun the same command to resume.')
        raise SystemExit(130)
    except Exception:
        logging.exception('Grad-CAM++ extraction failed.')
        raise
