"""CPU-only, image-level bootstrap of the fixed EfficientNet-B0 test predictions.
Run from the project root (or scripts/). No training, inference, or repartitioning.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
if ROOT.name.lower() == 'scripts':
    ROOT = ROOT.parent
VER = ROOT / 'results' / '01_model_verification'
OUT = ROOT / 'results' / 'bootstrap_evaluation'
EXPECTED_N = 5412
EXPECTED_CM = [[2594, 91], [73, 2654]]  # Current best_model.pth, Female/Male order
METRICS = ['accuracy', 'weighted_precision', 'weighted_recall', 'weighted_f1']


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_confusion_matrix(path):
    """Support both previously supplied verification CSV schemas."""
    labels = {'female': 0, 'male': 1}
    seen_ids, seen_paths = set(), set()
    cm = np.zeros((2, 2), dtype=np.int64)
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row['sample_index'])
            rel = (row.get('relative_path') or row.get('image_path') or '').replace('\\', '/')
            if not rel or idx in seen_ids or rel in seen_paths:
                raise ValueError(f'Missing or duplicated sample: {idx}, {rel}')
            seen_ids.add(idx)
            seen_paths.add(rel)
            # Inline script: true_class/predicted_class. Download: true_label/predicted_label.
            true = labels[(row.get('true_class') or row['true_label']).strip().lower()]
            pred = labels[(row.get('predicted_class') or row['predicted_label']).strip().lower()]
            if int(row['correct']) != int(true == pred):
                raise ValueError(f'Incorrect correctness flag at sample {idx}')
            cm[true, pred] += 1
    if seen_ids != set(range(EXPECTED_N)):
        raise ValueError(f'Incomplete or unexpected test predictions: {len(seen_ids)} records; expected {EXPECTED_N}.')
    return cm


def safe_div(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def metrics(cms):
    """Vectorized metrics, with support weights recomputed in each replicate."""
    tp = np.diagonal(cms, axis1=-2, axis2=-1).astype(float)
    support = cms.sum(axis=-1).astype(float)
    predicted = cms.sum(axis=-2).astype(float)
    n = support.sum(axis=-1)
    precision = safe_div(tp, predicted)
    recall = safe_div(tp, support)
    f1 = safe_div(2 * tp, support + predicted)
    return np.stack((tp.sum(axis=-1)/n,
                     (precision*support).sum(axis=-1)/n,
                     (recall*support).sum(axis=-1)/n,
                     (f1*support).sum(axis=-1)/n), axis=-1)


def write_csv(path, header, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterations', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.iterations < 2:
        parser.error('At least two bootstrap iterations are required.')
    predictions = VER / 'test_predictions.csv'
    verification = VER / 'verification_summary.json'
    configuration = VER / 'configuration.json'
    for path in (predictions, verification):
        if not path.is_file():
            raise FileNotFoundError(f'Required Step 1 result is missing: {path}')
    reference = json.loads(verification.read_text(encoding='utf-8-sig'))
    cm = read_confusion_matrix(predictions)
    if reference['test_samples'] != EXPECTED_N or cm.tolist() != reference['confusion_matrix']:
        raise ValueError('Prediction CSV and verification summary disagree.')
    if cm.tolist() != EXPECTED_CM:
        raise ValueError('Predictions do not match the current 96.97% model confusion matrix. Check the Step 1 output folder.')
    original = metrics(cm)
    reported = [reference['accuracy_percent']/100, reference['weighted_precision'],
                reference['weighted_recall'], reference['weighted_f1']]
    if not np.allclose(original, reported, rtol=0, atol=1e-6):
        raise ValueError('Prediction-derived metrics disagree with the verification summary.')
    cfg = json.loads(configuration.read_text(encoding='utf-8-sig')) if configuration.is_file() else {}
    checkpoint = ROOT / 'models' / 'best_model.pth'
    checkpoint_verified = False
    if checkpoint.is_file() and cfg.get('checkpoint_sha256'):
        if sha256(checkpoint) != cfg['checkpoint_sha256']:
            raise ValueError('best_model.pth differs from the Step 1 checkpoint hash.')
        checkpoint_verified = True
    OUT.mkdir(parents=True, exist_ok=True)

    # Each resampled image belongs to one of four (true, predicted) categories.
    # Multinomial sampling of these counts is exactly equivalent to sampling
    # N paired test labels with replacement for confusion-matrix-based metrics.
    rng = np.random.default_rng(args.seed)
    draws = rng.multinomial(EXPECTED_N, cm.ravel()/EXPECTED_N, size=args.iterations)
    values = metrics(draws.reshape(-1, 2, 2))
    lo, hi = np.percentile(values, [2.5, 97.5], axis=0)
    means = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1)
    results = []
    for j, name in enumerate(METRICS):
        results.append({'metric': name, 'original': float(original[j]),
                        'bootstrap_mean': float(means[j]), 'bootstrap_std': float(sd[j]),
                        'ci95_lower': float(lo[j]), 'ci95_upper': float(hi[j])})

    write_csv(OUT/'bootstrap_iterations.csv',
              ['iteration', 'female_female', 'female_male', 'male_female', 'male_male', *METRICS],
              ([i+1, *draws[i].tolist(), *values[i].tolist()] for i in range(args.iterations)))
    write_csv(OUT/'bootstrap_summary.csv', list(results[0]), (r.values() for r in results))
    metadata = {'model': 'EfficientNet-B0', 'test_samples': EXPECTED_N, 'iterations': args.iterations,
                'seed': args.seed, 'numpy_version': np.__version__, 'device': 'cpu',
                'method': 'ordinary nonparametric paired image-level bootstrap; multinomial equivalent',
                'confidence_interval': '95% percentile', 'confusion_matrix_order': ['Female', 'Male'],
                'confusion_matrix': cm.tolist(), 'predictions_sha256': sha256(predictions),
                'checkpoint_sha256': cfg.get('checkpoint_sha256'), 'checkpoint_hash_verified': checkpoint_verified,
                'metric_scale': '0 to 1', 'metrics': results,
                'limitation': 'Conditional on the fixed trained model and test partition. Image-level resampling assumes independent images; within-writer dependence may make intervals too narrow. Not cross-validation or training stability.'}
    tmp = OUT/'bootstrap_summary.json.tmp'
    tmp.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(OUT/'bootstrap_summary.json')
    print(f'Completed {args.iterations:,} bootstrap iterations on CPU (seed={args.seed}).')
    print(f'Test samples: {EXPECTED_N:,}; accuracy: {original[0]*100:.4f}%')
    print('All values below are proportions (0–1).')
    print(f'{"Metric":<22} {"Original":>10} {"Mean":>10} {"SD":>10} {"95% CI":>25}')
    for r in results:
        print(f'{r["metric"]:<22} {r["original"]:10.6f} {r["bootstrap_mean"]:10.6f} {r["bootstrap_std"]:10.6f} [{r["ci95_lower"]:.6f}, {r["ci95_upper"]:.6f}]')
    print(f'Results: {OUT}')
    if not checkpoint_verified:
        print('Note: checkpoint hash was not independently checked; prediction metrics match the supplied verification summary.')


if __name__ == '__main__':
    main()
