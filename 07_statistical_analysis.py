"""CursiveXAI-GP Step 7: image-level statistical analysis (CPU, no retraining).
Uses full-test spatial metrics and paired faithfulness data for the 180 selected images.
Run from the project root: python 07_statistical_analysis.py
Dependencies: numpy pandas scipy
"""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import stats
import scipy

ROOT = Path(__file__).resolve().parent
if ROOT.name.lower() == 'scripts':
    ROOT = ROOT.parent
RESULTS = ROOT / 'results'
SPATIAL = RESULTS / '04_quantitative_spatial_analysis' / 'quantitative_xai_results.csv'
FAITH = RESULTS / '06_faithfulness' / 'faithfulness_results.csv'
SELECTED = RESULTS / '05_structured_samples' / 'selected_180_samples.csv'
OUT = RESULTS / '07_statistical_analysis'
METHODS = ['Grad-CAM++', 'Grad-CAM', 'Random']
METRICS = ['handwriting_occupancy', 'handwriting_span',
           'foreground_attribution_ratio', 'foreground_attribution_enrichment',
           'normalized_activation_entropy'] + [f'{m}_{t}' for t in (30,50,70)
           for m in ('activation_coverage','foreground_activation_coverage')]
SEED = 42


def require_columns(df, columns, name):
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f'{name}: missing columns {sorted(missing)}')


def holm(frame, column='p_value'):
    """Adjust all finite p-values in a specified family of comparisons."""
    frame = frame.copy()
    p = frame[column].to_numpy(dtype=float)
    ix = np.flatnonzero(np.isfinite(p))
    order = ix[np.argsort(p[ix], kind='stable')]
    corrected = np.full(len(p), np.nan)
    corrected[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(order),0,-1)))
    frame['p_holm'] = corrected
    frame['reject_holm_0_05'] = frame['p_holm'].lt(.05)
    return frame


def atomic_csv(df, path):
    tmp = path.with_suffix('.csv.tmp')
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def paired_analysis(f):
    require_columns(f, ['sample_index','method','xai_group','true_class','predicted_class',
                        'deletion_auc','insertion_auc','white_baseline_probability'], 'Faithfulness')
    if len(f) != 540 or f.duplicated(['sample_index','method']).any() or set(f.method) != set(METHODS):
        raise ValueError('Expected exactly 180 distinct samples with three methods each.')
    if f.sample_index.nunique()!=180 or not f.groupby('sample_index').size().eq(3).all():
        raise ValueError('Incomplete paired records.')
    for col in ['xai_group','true_class','predicted_class','white_baseline_probability']:
        if not f.groupby('sample_index')[col].nunique().eq(1).all():
            raise ValueError(f'Inconsistent per-image metadata: {col}')
    unique = f.drop_duplicates('sample_index')
    if len(unique.groupby('xai_group'))!=6 or not unique.groupby('xai_group').size().eq(30).all():
        raise ValueError('Expected six groups of 30 samples.')
    omnibus, pairs = [], []
    for metric in ['deletion_auc','insertion_auc']:
        w = f.pivot(index='sample_index', columns='method', values=metric)[METHODS]
        if not np.isfinite(w.to_numpy()).all() or not ((w>=0)&(w<=1)).all().all():
            raise ValueError(f'Invalid AUC values for {metric}')
        s = stats.friedmanchisquare(*(w[m] for m in METHODS))
        omnibus.append(dict(metric=metric,n=len(w),chi_square=float(s.statistic),df=2,
                            kendall_w=float(s.statistic/(len(w)*2)),p_value=float(s.pvalue)))
        for a,b in combinations(METHODS,2):
            # Positive improvement always favors method A.
            d = (w[b]-w[a] if metric=='deletion_auc' else w[a]-w[b]).to_numpy()
            nz=d[d!=0]
            if len(nz):
                ranks=stats.rankdata(abs(nz))
                rb=float((ranks[nz>0].sum()-ranks[nz<0].sum())/ranks.sum())
                # Explicit asymptotic Wilcoxon test handles ties and zero differences.
                test=stats.wilcoxon(d,alternative='two-sided',zero_method='wilcox',method='approx')
                p=float(test.pvalue); statistic=float(test.statistic)
            else:
                rb=0.; p=1.; statistic=0.
            pairs.append(dict(metric=metric,method_a=a,method_b=b,n=len(d),
                              mean_a=float(w[a].mean()),mean_b=float(w[b].mean()),
                              mean_improvement=float(d.mean()),median_improvement=float(np.median(d)),
                              wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum()),
                              rank_biserial=rb,wilcoxon_statistic=statistic,p_value=p))
    baseline=unique.groupby('predicted_class').white_baseline_probability.agg(['count','mean','min','max']).reset_index()
    subgroup=f.groupby(['xai_group','method'])[['deletion_auc','insertion_auc']].agg(['mean','std','median'])
    subgroup.columns=['_'.join(c) for c in subgroup.columns]
    return holm(pd.DataFrame(omnibus)),holm(pd.DataFrame(pairs)),baseline,subgroup.reset_index()


def spatial_analysis(d):
    require_columns(d,['sample_index','true_class','predicted_class','correct','confidence']+METRICS,'Spatial')
    if len(d)!=5412 or d.sample_index.nunique()!=5412 or sorted(d.sample_index.tolist())!=list(range(5412)):
        raise ValueError('Expected 5,412 unique spatial measurements.')
    if not d.correct.isin([0,1]).all() or d.correct.sum()!=5248:
        raise ValueError('Unexpected correctness distribution.')
    truth=d.true_class.str.lower(); pred=d.predicted_class.str.lower()
    if not (d.correct.to_numpy()==(truth==pred).astype(int).to_numpy()).all():
        raise ValueError('Correctness labels do not match class labels.')
    if not np.array_equal(pd.crosstab(truth,pred).reindex(index=['female','male'],columns=['female','male'],fill_value=0).to_numpy(),[[2594,91],[73,2654]]):
        raise ValueError('Unexpected confusion matrix.')
    if not np.isfinite(d.confidence).all() or not d.confidence.between(.5,1).all():
        raise ValueError('Invalid confidence values.')
    groups={'all':d,'female':d[truth=='female'],'male':d[truth=='male']}
    comparisons=[]
    for name,g in groups.items():
        for m in METRICS:
            a=g.loc[g.correct==1,m].dropna().to_numpy(float)
            b=g.loc[g.correct==0,m].dropna().to_numpy(float)
            if not len(a) or not len(b):
                continue
            test=stats.mannwhitneyu(a,b,alternative='two-sided',method='asymptotic')
            comparisons.append(dict(group=name,metric=m,n_correct=len(a),n_incorrect=len(b),
                mean_correct=a.mean(),mean_incorrect=b.mean(),median_correct=np.median(a),
                median_incorrect=np.median(b),mean_difference=a.mean()-b.mean(),
                mann_whitney_u=test.statistic,cliffs_delta=2*test.statistic/(len(a)*len(b))-1,p_value=test.pvalue))
    corr=[]
    for name,g in {'all':d,'correct':d[d.correct==1],'incorrect':d[d.correct==0]}.items():
        for m in METRICS:
            q=g[['confidence',m]].dropna()
            if len(q)<3 or q.confidence.nunique()<2 or q[m].nunique()<2:
                rho=p=np.nan
            else:
                s=stats.spearmanr(q.confidence,q[m]);rho,p=s.statistic,s.pvalue
            corr.append(dict(group=name,metric=m,n=len(q),rho=rho,p_value=p))
    # Full matrix of descriptive rank correlations (no pairwise significance claims).
    matrix=d[['confidence']+METRICS].corr(method='spearman')
    return holm(pd.DataFrame(comparisons)),holm(pd.DataFrame(corr)),matrix


def main():
    for path in [SPATIAL,FAITH,SELECTED]:
        if not path.is_file(): raise FileNotFoundError(f'Missing required input: {path}')
    d=pd.read_csv(SPATIAL); f=pd.read_csv(FAITH); selected=pd.read_csv(SELECTED)
    require_columns(selected,['sample_index','xai_group'],'Selected samples')
    if len(selected)!=180 or selected.sample_index.nunique()!=180:
        raise ValueError('Invalid selection file.')
    a=f.drop_duplicates('sample_index').set_index('sample_index').xai_group.sort_index()
    b=selected.set_index('sample_index').xai_group.sort_index()
    if not a.equals(b) or not set(a.index).issubset(set(d.sample_index)):
        raise ValueError('Faithfulness sample IDs or groups do not match the selection.')
    z=f.drop_duplicates('sample_index').set_index('sample_index').sort_index()
    ds=d.set_index('sample_index').loc[z.index]
    for c in ['image_path','true_class','predicted_class','correct']:
        if not (z[c].to_numpy()==ds[c].to_numpy()).all():
            raise ValueError(f'Faithfulness and spatial records differ: {c}')
    omnibus,pairs,baseline,subgroups=paired_analysis(f)
    comp,corr,matrix=spatial_analysis(d)
    OUT.mkdir(parents=True,exist_ok=True)
    for name,frame in [('faithfulness_friedman',omnibus),('faithfulness_pairwise',pairs),
        ('white_baseline_by_predicted_class',baseline),('faithfulness_subgroups',subgroups),
        ('spatial_correct_vs_incorrect',comp),('confidence_correlations',corr),
        ('spatial_correlation_matrix',matrix.reset_index(names='metric'))]:
        atomic_csv(frame,OUT/(name+'.csv'))
    summary={'status':'COMPLETE','spatial_images':len(d),'faithfulness_images':len(selected),
             'correct':int(d.correct.sum()),'incorrect':int((d.correct==0).sum()),
             'significant_paired_comparisons_holm':int(pairs.reject_holm_0_05.sum()),
             'significant_spatial_comparisons_holm':int(comp.reject_holm_0_05.sum()),
             'significant_confidence_correlations_holm':int(corr.reject_holm_0_05.sum()),
             'scipy_version':scipy.__version__, 'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [SPATIAL,FAITH,SELECTED]},
             'notes':['All p-values are nominal image-level exploratory estimates; dependence between images may affect inference.',
                      'Holm adjustment is applied separately across each output family: 2 omnibus tests, 6 paired tests, up to 33 spatial comparisons, up to 33 confidence correlations.',
                      'Faithfulness inference is conditional on the selected 180 extreme-confidence samples and white replacement protocol.',
                      'Positive paired rank-biserial effect and improvement favor method A; positive Cliffs delta favors correct cases.',
                      'Confidence associations are descriptive, not causal.']}
    tmp=OUT/'statistical_summary.json.tmp';tmp.write_text(json.dumps(summary,indent=2),encoding='utf-8');tmp.replace(OUT/'statistical_summary.json')
    print(pairs[['metric','method_a','method_b','mean_improvement','rank_biserial','p_holm']].to_string(index=False))
    print('\nWhite baseline by predicted class:\n',baseline.to_string(index=False))
    print('\n'+json.dumps(summary,indent=2)); print('\nSaved to',OUT)


if __name__=='__main__':
    main()
