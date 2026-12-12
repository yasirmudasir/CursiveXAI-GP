"""CursiveXAI-GP: Step 4, quantitative spatial attribution analysis on CPU.
Requires complete Step 2 Grad-CAM++ maps and Step 3 foreground masks.
Run --limit 10 for a pilot, then without --limit for the remaining samples.
Does not train or run a CNN. Results are saved per image to SQLite.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import logging
import sqlite3
from collections import Counter

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if ROOT.name.lower() == 'scripts':
    ROOT = ROOT.parent
H, W = 237, 1263
N = 5412
EXPECTED_CM = [[2594, 91], [73, 2654]]
THRESHOLDS = (0.3, 0.5, 0.7)
BASE_METRICS = ['handwriting_occupancy', 'handwriting_span',
                'foreground_attribution_ratio', 'foreground_attribution_enrichment',
                'normalized_activation_entropy']
ATTR_METRICS = BASE_METRICS[2:] + [f'{m}_{int(t*100):02d}' for t in THRESHOLDS for m in ('activation_coverage','foreground_activation_coverage')]
METRICS = BASE_METRICS + ATTR_METRICS[3:]
FIELDS = ['sample_index','image_path','true_label','predicted_label','true_class',
          'predicted_class','confidence','cam_confidence','correct','map_path','mask_path',
          'quality_flag','zero_map','foreground_pixels'] + METRICS


def load_json(p):
    return json.loads(p.read_text(encoding='utf-8'))


def save_json(p, obj):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(p)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_index(p):
    records = {}
    with p.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            i = int(row['sample_index'])
            if i in records or not 0 <= i < N:
                raise ValueError(f'Invalid/duplicate sample index {i} in {p}')
            records[i] = row
    if set(records) != set(range(N)):
        raise ValueError(f'{p} must contain exactly {N} unique sample indices.')
    return records


def spatial_metrics(cam, mask, quality_flag='ok'):
    """Use normalized nonnegative CAM, and a binary mask (255 = ink).
    Undefined ratios/entropy are returned as None, not zero.
    Enrichment = FAR / foreground fraction; 1 is uniform attribution baseline.
    All reported ratios use [0,1] scale except enrichment (unbounded).
    """
    if cam.ndim != 2 or cam.shape != mask.shape:
        raise ValueError('CAM/mask shape mismatch')
    if not np.isfinite(cam).all() or cam.min() < 0 or cam.max() > 1.00001:
        raise ValueError('Invalid normalized CAM values')
    if not np.isin(mask, [0,255]).all():
        raise ValueError('Mask is not binary 0/255')
    a = cam.astype(np.float64, copy=False)
    ink = mask == 255
    num_ink = int(ink.sum())
    occupancy = num_ink / a.size
    cols = np.flatnonzero(ink.any(axis=0))
    span = float((cols[-1]-cols[0]+1)/a.shape[1]) if cols.size else None
    mass = float(a.sum())
    result = dict.fromkeys(METRICS)
    result.update(foreground_pixels=num_ink, handwriting_occupancy=occupancy,
                  handwriting_span=span, zero_map=int(mass == 0))
    # Degenerate masks are explicitly flagged. Keep measurable whole-image CAM metrics.
    valid_ink = quality_flag == 'ok' and 0 < num_ink < a.size
    if mass > 0:
        p = a[a > 0] / mass
        result['normalized_activation_entropy'] = float(-np.sum(p*np.log(p))/np.log(a.size))
        if valid_ink:
            far = float(a[ink].sum()/mass)
            result['foreground_attribution_ratio'] = far
            result['foreground_attribution_enrichment'] = far/occupancy
        for t in THRESHOLDS:
            hot = a >= t
            suffix = f'{int(t*100):02d}'
            result['activation_coverage_'+suffix] = float(hot.mean())
            if valid_ink:
                result['foreground_activation_coverage_'+suffix] = float(hot[ink].mean())
    return result


def write_csv(path, rows, fields):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def export(conn, out):
    rows = [json.loads(r[0]) for r in conn.execute('SELECT record FROM measurements ORDER BY sample_index')]
    write_csv(out/'quantitative_xai_results.csv', rows, FIELDS)
    groups = {'all': rows}
    for r in rows:
        group = 'correct' if r['correct'] else 'incorrect'
        cls = r['true_class'].lower()
        for name in (group, cls, f'{cls}_{group}'):
            groups.setdefault(name, []).append(r)
    stats = []
    for group, records in groups.items():
        for metric in METRICS + ['confidence']:
            a = np.array([r[metric] for r in records if r[metric] is not None], dtype=float)
            n = len(a)
            s = {'group': group, 'metric': metric, 'group_n':len(records), 'valid_n':n,
                 'missing_n':len(records)-n, 'mean':None,'sd':None,'median':None,
                 'q1':None,'q3':None,'iqr':None,'min':None,'max':None}
            if n:
                q1, med, q3 = np.percentile(a, [25,50,75])
                s.update(mean=float(a.mean()), sd=float(a.std(ddof=1)) if n>1 else None,
                         median=float(med), q1=float(q1), q3=float(q3), iqr=float(q3-q1),
                         min=float(a.min()),max=float(a.max()))
            stats.append(s)
    write_csv(out/'group_statistics.csv', stats, list(stats[0]))
    summary = {'status':'COMPLETE' if len(rows)==N else 'PARTIAL', 'completed':len(rows),
               'total':N, 'remaining':N-len(rows), 'zero_maps':sum(r['zero_map'] for r in rows),
               'mask_quality_flags':dict(Counter(r['quality_flag'] for r in rows)),
               'correct':sum(r['correct'] for r in rows), 'incorrect':sum(1-r['correct'] for r in rows),
               'thresholds':list(THRESHOLDS), 'overall_statistics':[s for s in stats if s['group']=='all'],
               'note':'Descriptive image-level attribution metrics. Spatial overlap is not causal faithfulness. Resized CAMs are coarse spatial explanations, not exact stroke-level evidence. Flagged/undefined measurements are retained as missing.'}
    save_json(out/'quantitative_summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit',type=int,default=None,help='Maximum new images in this run.')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    ver = ROOT/'results'/'01_model_verification'
    cam_dir = ROOT/'results'/'02_gradcam_maps'
    mask_dir = ROOT/'results'/'03_foreground_masks'
    out = ROOT/'results'/'04_quantitative_spatial_analysis'
    out.mkdir(parents=True,exist_ok=True)
    (ROOT/'logs').mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(ROOT/'logs'/'04_quantitative_spatial_analysis.log',encoding='utf-8'),logging.StreamHandler()])
    cam_summary = load_json(cam_dir/'generation_summary.json')
    mask_summary = load_json(mask_dir/'mask_summary.json')
    for name,s in [('Grad-CAM++',cam_summary),('foreground mask',mask_summary)]:
        if s['status']!='COMPLETE' or s['completed']!=N or s['total']!=N or s['remaining']!=0 or s['shape']!=[H,W]:
            raise RuntimeError(f'{name} generation must be complete before Step 4.')
    v = load_json(ver/'verification_summary.json')
    if v['test_samples'] != N or v['confusion_matrix'] != EXPECTED_CM:
        raise RuntimeError('Unexpected Step 1 confusion matrix. Do not mix checkpoints.')
    configs = [load_json(p/'configuration.json') for p in (ver,cam_dir,mask_dir)]
    if len({c['dataset_manifest_sha256'] for c in configs}) != 1:
        raise RuntimeError('Dataset manifest mismatch among Steps 1–3.')
    if configs[0]['checkpoint_sha256'] != configs[1]['checkpoint_sha256'] or configs[1]['predictions_sha256']!=digest(ver/'test_predictions.csv'):
        raise RuntimeError('Grad-CAM++ maps do not correspond to current model predictions.')
    if cam_summary['method']!='Grad-CAM++' or cam_summary['target_layer']!='features[-1]' or cam_summary['target_class']!='predicted class' or not cam_summary['eigen_smooth'] or cam_summary['aug_smooth']:
        raise RuntimeError('Unexpected Grad-CAM++ settings.')
    cam_index = cam_dir/'activation_map_index.csv'
    mask_index = mask_dir/'foreground_mask_index.csv'
    cams, masks = read_index(cam_index), read_index(mask_index)
    cm = [[0,0],[0,0]]
    classes = {'female':0,'male':1}
    # Preflight: verify each matching identity, and capture file metadata for safe resume.
    file_manifest = hashlib.sha256()
    for i,c in cams.items():
        m = masks[i]
        if any(c[k]!=m[k] for k in ('image_path','true_label','true_class')):
            raise RuntimeError(f'CAM and mask sample identity mismatch: {i}')
        t,p = classes[c['true_class'].lower()],classes[c['predicted_class'].lower()]
        if int(c['correct'])!=int(t==p):
            raise RuntimeError(f'Invalid correctness flag: {i}')
        conf = float(c['confidence'])
        if not np.isfinite(conf) or not 0.5 <= conf <= 1:
            raise RuntimeError(f'Invalid confidence: {i}')
        cm[t][p]+=1
        for row,key in ((c,'map_path'),(m,'mask_path')):
            path = ROOT/row[key]
            st=path.stat()
            file_manifest.update(json.dumps([row[key],st.st_size,st.st_mtime_ns]).encode())
    if cm != EXPECTED_CM:
        raise RuntimeError('Activation index confusion matrix differs from verified results.')
    cfg = {'version':1, 'sample_count':N,'shape':[H,W], 'thresholds':list(THRESHOLDS),
           'dataset_manifest_sha256':configs[0]['dataset_manifest_sha256'],
           'checkpoint_sha256':configs[0]['checkpoint_sha256'],
           'activation_index_sha256':digest(cam_index),'mask_index_sha256':digest(mask_index),
           'input_file_manifest_sha256':file_manifest.hexdigest(),
           'numpy':np.__version__,'opencv':cv2.__version__,
           'mask_encoding':'255 ink, 0 background','threshold_rule':'>= threshold',
           'undefined_policy':'missing, not zero'}
    cp,db=out/'configuration.json',out/'measurements.sqlite3'
    if cp.exists():
        if load_json(cp)!=cfg:
            raise RuntimeError('Inputs/settings changed. Archive prior Step 4 results before rerunning.')
    elif db.exists():
        raise RuntimeError('Existing database lacks configuration.')
    else:
        save_json(cp,cfg)
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS measurements(sample_index INTEGER PRIMARY KEY, record TEXT NOT NULL)')
        conn.commit()
        done = {r[0] for r in conn.execute('SELECT sample_index FROM measurements')}
        if not done.issubset(cams):
            raise RuntimeError('Invalid stored sample indices.')
        pending = sorted(set(cams)-done)
        if args.limit is not None and len(pending)>args.limit:
            pending=[pending[j] for j in np.linspace(0,len(pending)-1,args.limit,dtype=int)]
        try:
            for i in tqdm(pending,desc='Quantitative spatial metrics (CPU)',unit='image'):
                c,m=cams[i],masks[i]
                cam=np.load(ROOT/c['map_path'],allow_pickle=False)
                mask=cv2.imread(str(ROOT/m['mask_path']),cv2.IMREAD_UNCHANGED)
                if mask is None or cam.shape!=(H,W) or mask.shape!=(H,W) or cam.dtype!=np.float32 or mask.dtype!=np.uint8:
                    raise ValueError(f'Invalid map/mask shape or dtype: {i}')
                metrics=spatial_metrics(cam,mask,m['quality_flag'])
                if metrics['foreground_pixels']!=int(m['foreground_pixels']) or metrics['zero_map']!=int(c['zero_map']):
                    raise ValueError(f'Map/mask contents disagree with index: {i}')
                if not np.isclose(metrics['handwriting_occupancy'],float(m['handwriting_occupancy'])):
                    raise ValueError(f'Occupancy mismatch: {i}')
                rec={k:c[k] for k in ('image_path','true_class','predicted_class','map_path')}
                rec.update(sample_index=i,true_label=int(c['true_label']),predicted_label=int(c['predicted_label']),
                           confidence=float(c['confidence']),cam_confidence=float(c['cam_confidence']),correct=int(c['correct']),
                           mask_path=m['mask_path'],quality_flag=m['quality_flag'],**metrics)
                conn.execute('INSERT INTO measurements VALUES (?,?)',(i,json.dumps(rec,allow_nan=False)))
                conn.commit()
        finally:
            summary=export(conn,out)
        print(json.dumps({k:v for k,v in summary.items() if k!='overall_statistics'},indent=2))
        print('Results:',out)


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted; saved measurements will be reused on restart.')
        raise SystemExit(130)
    except Exception:
        logging.exception('Step 4 failed.')
        raise
