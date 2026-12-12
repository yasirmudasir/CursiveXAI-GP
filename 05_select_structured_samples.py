"""Select 180 disjoint samples for CursiveXAI-GP's structured XAI evaluation.
Uses completed Step 4 records; does not train a model or change dataset splits.
Run from the project root: python 05_select_structured_samples.py
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if ROOT.name.lower() == 'scripts':
    ROOT = ROOT.parent
SOURCE = ROOT / 'results' / '04_quantitative_spatial_analysis'
OUT = ROOT / 'results' / '05_structured_samples'
N, PER_GROUP, SEED = 5412, 30, 42
CM = np.array([[2594,91],[73,2654]])


def atomic_json(path, obj):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def atomic_csv(path, frame):
    tmp = path.with_suffix('.csv.tmp')
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def select(df):
    required = {'sample_index','image_path','true_class','predicted_class','correct',
                'confidence','map_path','mask_path','zero_map','quality_flag'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required-set(df.columns)}')
    df = df.sort_values('sample_index').copy()
    if len(df) != N or df.sample_index.tolist() != list(range(N)) or df.image_path.duplicated().any():
        raise ValueError('Expected 5,412 unique test image records.')
    truth = df.true_class.str.lower()
    pred = df.predicted_class.str.lower()
    if set(truth) != {'female','male'} or not set(pred).issubset({'female','male'}):
        raise ValueError('Unexpected class labels.')
    if not np.array_equal(df.correct.to_numpy(), (truth==pred).astype(int).to_numpy()):
        raise ValueError('Incorrect correctness flags.')
    observed = pd.crosstab(truth,pred).reindex(index=['female','male'],columns=['female','male'],fill_value=0).to_numpy()
    if not np.array_equal(observed, CM):
        raise ValueError(f'Unexpected confusion matrix: {observed}')
    if not np.isfinite(df.confidence).all() or not df.confidence.between(0.5,1).all():
        raise ValueError('Invalid predicted-class confidences.')
    if not (df.zero_map.eq(0) & df.quality_flag.eq('ok')).all():
        raise ValueError('Unexpected map/mask quality flags; investigate before selection.')
    # Use seeded random tie ranks to avoid selecting solely by file ordering when
    # float32 confidence is exactly equal (e.g. many probabilities equal 1.0).
    df['_tie_rank'] = np.random.default_rng(SEED).permutation(N)
    parts, groups = [], []
    for cls in ('female','male'):
        correct = df[(truth==cls)&df.correct.eq(1)]
        wrong = df[(truth==cls)&df.correct.eq(0)]
        if len(correct)<2*PER_GROUP or len(wrong)<PER_GROUP:
            raise ValueError(f'Insufficient samples for {cls}')
        high = correct.sort_values(['confidence','_tie_rank'],ascending=[False,True]).head(PER_GROUP)
        low = correct[~correct.sample_index.isin(high.sample_index)].sort_values(['confidence','_tie_rank'],ascending=[True,True]).head(PER_GROUP)
        error = wrong.sort_values(['confidence','_tie_rank'],ascending=[False,True]).head(PER_GROUP)
        for condition, chosen in [('correct_high_confidence',high),('correct_low_confidence',low),('incorrect_high_confidence',error)]:
            chosen = chosen.copy()
            chosen['xai_group'] = f'{cls}_{condition}'
            chosen['condition'] = condition
            chosen['group_rank'] = range(1,len(chosen)+1)
            parts.append(chosen.drop(columns='_tie_rank'))
            groups.append({'group':f'{cls}_{condition}', 'count':len(chosen),
                           'confidence_min':float(chosen.confidence.min()),
                           'confidence_max':float(chosen.confidence.max()),
                           'confidence_mean':float(chosen.confidence.mean())})
    result = pd.concat(parts,ignore_index=True)
    if len(result)!=180 or result.sample_index.duplicated().any():
        raise RuntimeError('Selection is not 180 distinct samples.')
    return result, groups


def main():
    summary = json.loads((SOURCE/'quantitative_summary.json').read_text(encoding='utf-8'))
    if summary['status']!='COMPLETE' or summary['completed']!=N or summary['remaining']!=0:
        raise RuntimeError('Complete Step 4 first.')
    path = SOURCE/'quantitative_xai_results.csv'
    df = pd.read_csv(path)
    result, groups = select(df)
    OUT.mkdir(parents=True,exist_ok=True)
    cfg = {'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
           'seed':SEED,'samples_per_group':PER_GROUP,'source_samples':N,
           'ranking':'predicted-class confidence; seeded random tie-breaking; disjoint high and low correct groups'}
    cp = OUT/'configuration.json'
    if cp.exists() and json.loads(cp.read_text(encoding='utf-8'))!=cfg:
        raise RuntimeError('Inputs/settings changed. Archive prior Step 5 results first.')
    atomic_json(cp,cfg)
    atomic_csv(OUT/'selected_180_samples.csv',result)
    metrics = ['confidence','handwriting_occupancy','handwriting_span','foreground_attribution_ratio',
               'foreground_attribution_enrichment','normalized_activation_entropy']
    metrics += [f'{m}_{t}' for t in (30,50,70) for m in ('activation_coverage','foreground_activation_coverage')]
    records = []
    for name,g in result.groupby('xai_group',sort=False):
        for metric in metrics:
            x = pd.to_numeric(g[metric],errors='raise').dropna().to_numpy()
            records.append({'group':name,'metric':metric,'n':len(x),'mean':np.mean(x),'sd':np.std(x,ddof=1),
                            'median':np.median(x),'q1':np.percentile(x,25),'q3':np.percentile(x,75)})
    atomic_csv(OUT/'selected_group_statistics.csv',pd.DataFrame(records))
    atomic_json(OUT/'selection_summary.json',{'status':'COMPLETE','selected':len(result),'groups':groups,
                'note':'Extreme-confidence selection is purposive and not a representative random sample.'})
    print(pd.DataFrame(groups).to_string(index=False))
    print('Saved 180 distinct samples in:',OUT)

if __name__=='__main__':
    main()
