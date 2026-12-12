"""CursiveXAI-GP Step 8: Gaussian-blur baseline sensitivity analysis.
Reuses Step 6's exact 180 samples, rankings, grid, steps and random seeds.
Only the replacement baseline changes. Original Step 6 files are preserved.
Run --limit 6 for a pilot (one sample per group), then omit --limit.
Uses existing Step 2 Grad-CAM++ maps, generates Grad-CAM maps using the
same target and smoothing, and compares against three random rankings.
No training. Saves completed sample records transactionally to SQLite.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import importlib.metadata
import json
import logging
import sqlite3
import platform
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if ROOT.name.lower() == 'scripts':
    ROOT = ROOT.parent
OUT = ROOT / 'results' / '08_baseline_sensitivity'
WHITE_OUT = ROOT / 'results' / '06_faithfulness'
BLUR_SIGMA = 16.0
BLUR_KERNEL = 97
SEL = ROOT / 'results' / '05_structured_samples'
QUANT = ROOT / 'results' / '04_quantitative_spatial_analysis'
VER = ROOT / 'results' / '01_model_verification'
CAM = ROOT / 'results' / '02_gradcam_maps'
H,W = 237,1263
GRID = (8,40)
STEPS = 20
RANDOM_REPEATS = 3
SEED = 42
METHODS = ['Grad-CAM++','Grad-CAM','Random']


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def save_json(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(p)


def save_csv(p,df):
    tmp=p.with_suffix(p.suffix+'.tmp')
    df.to_csv(tmp,index=False)
    tmp.replace(p)


def make_grid():
    # Partition every pixel into one of 320 nonoverlapping blocks.
    ids=np.empty((H,W),dtype=np.int32)
    ys=np.array_split(np.arange(H),GRID[0]); xs=np.array_split(np.arange(W),GRID[1])
    for r,y in enumerate(ys):
        for c,x in enumerate(xs):
            ids[np.ix_(y,x)]=r*GRID[1]+c
    return ids


def rank_map(a,ids,tie):
    if a.shape!=ids.shape or not np.isfinite(a).all() or a.min()<0 or a.max()>1.00001:
        raise ValueError('Invalid CAM map.')
    # A degenerate all-zero map receives a seeded tie-only ranking; it is
    # explicitly flagged in the output, not silently discarded.
    n=GRID[0]*GRID[1]
    scores=np.bincount(ids.ravel(),weights=a.ravel(),minlength=n)/np.bincount(ids.ravel(),minlength=n)
    return np.lexsort((tie,-scores))


def perturbation_masks(order,ids):
    # Exact area fraction is used as the AUC horizontal axis, not rounded step count.
    rank=np.empty(len(order),dtype=np.int32); rank[order]=np.arange(len(order))
    grid_rank=rank[ids]
    cuts=np.rint(np.linspace(0,len(order),STEPS+1)).astype(int)
    masks=np.stack([grid_rank<c for c in cuts])
    fractions=masks.mean(axis=(1,2))
    return masks,fractions


def auc(x,y):
    x=np.asarray(x); y=np.asarray(y)
    if not np.isfinite(y).all() or np.any(y<0) or np.any(y>1) or np.any(np.diff(x)<=0):
        raise ValueError('Invalid perturbation curve.')
    return float(np.sum(np.diff(x)*(y[:-1]+y[1:])/2))


def curves(model,x,baseline,target,order,ids,batch,original,base_prob):
    import torch
    masks,fractions=perturbation_masks(order,ids)
    # Evaluate intermediate points only; endpoints are shared across methods.
    delete=[original]; insert=[base_prob]
    with torch.inference_mode():
        for k in range(1,STEPS,batch):
            m=torch.from_numpy(masks[k:min(k+batch,STEPS)]).unsqueeze(1)
            deletion=torch.where(m,baseline,x)
            insertion=torch.where(m,x,baseline)
            # Keep memory bounded by running deletion and insertion separately.
            for z,vals in [(deletion,delete),(insertion,insert)]:
                p=model(z).softmax(dim=1)[:,target]
                vals.extend(p.cpu().tolist())
    delete.append(base_prob); insert.append(original)
    return {'fraction':fractions.tolist(),'deletion':delete,'insertion':insert,
            'deletion_auc':auc(fractions,delete),'insertion_auc':auc(fractions,insert)}


def import_step2():
    for p in (ROOT/'02_generate_gradcam_maps.py',ROOT/'scripts'/'02_generate_gradcam_maps.py'):
        if p.is_file():
            spec=importlib.util.spec_from_file_location('verified_gradcam_step2',p)
            mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError('Keep 02_generate_gradcam_maps.py in the project root or scripts folder.')


def export(conn, total=180):
    records=[json.loads(r[0]) for r in conn.execute('SELECT record FROM faithfulness ORDER BY sample_index')]
    scores=[]; raw_curves=[]; replicate_scores=[]
    for rec in records:
        common={k:rec[k] for k in ('sample_index','image_path','xai_group','true_class','predicted_class','correct','confidence','original_probability','blur_baseline_probability','gradcam_zero_map','gradcamplusplus_zero_map')}
        for method in METHODS:
            runs=rec['methods'][method]
            scores.append({**common,'method':method,'replicates':len(runs),
                           'deletion_auc':float(np.mean([r['deletion_auc'] for r in runs])),
                           'insertion_auc':float(np.mean([r['insertion_auc'] for r in runs]))})
            for j,r in enumerate(runs,1):
                replicate_scores.append({**common,'method':method,'replicate':j,'deletion_auc':r['deletion_auc'],'insertion_auc':r['insertion_auc']})
                for step,(f,d,i) in enumerate(zip(r['fraction'],r['deletion'],r['insertion'])):
                    raw_curves.append({'sample_index':rec['sample_index'],'xai_group':rec['xai_group'],'method':method,
                                       'replicate':j,'step':step,'fraction':f,'deletion_probability':d,'insertion_probability':i})
    if scores:
        df=pd.DataFrame(scores)
        save_csv(OUT/'faithfulness_results.csv',df)
        save_csv(OUT/'faithfulness_replicates.csv',pd.DataFrame(replicate_scores))
        save_csv(OUT/'perturbation_curves.csv',pd.DataFrame(raw_curves))
        stats=[]
        for name,group in [('all',df)]+list(df.groupby('xai_group',sort=True)):
            for method,g in group.groupby('method',sort=False):
                for metric in ('deletion_auc','insertion_auc'):
                    x=g[metric].to_numpy()
                    stats.append({'group':name,'method':method,'metric':metric,'n':len(x),'mean':float(x.mean()),
                                  'sd':float(x.std(ddof=1)) if len(x)>1 else None,'median':float(np.median(x)),
                                  'q1':float(np.percentile(x,25)),'q3':float(np.percentile(x,75))})
        save_csv(OUT/'faithfulness_group_statistics.csv',pd.DataFrame(stats))
        overall=[s for s in stats if s['group']=='all']
    else:
        overall=[]
    summary={'status':'COMPLETE' if len(records)==total else 'PARTIAL','completed':len(records),'total':total,
             'remaining':total-len(records),'methods':METHODS,'random_repeats':RANDOM_REPEATS,'grid':list(GRID),'steps':STEPS,
             'baseline':'Gaussian-blurred input image','blur_sigma':BLUR_SIGMA,'blur_kernel':BLUR_KERNEL,'device':'cpu','overall_statistics':overall,
             'zero_gradcam_maps':sum(r['gradcam_zero_map'] for r in records),'zero_gradcamplusplus_maps':sum(r['gradcamplusplus_zero_map'] for r in records),
             'note':'Lower deletion AUC and higher insertion AUC are preferable under this specific perturbation protocol. Random scores average independent rankings per image. Blurred replacement may retain class evidence and cause distribution shift. Selected extreme-confidence cases are not a representative random test sample. Compare with Step 6 under white replacement.'}
    save_json(OUT/'faithfulness_summary.json',summary)
    return summary


def make_blurred_baseline(x,mean,std):
    import torch
    import cv2
    # All three channels were replicated from one grayscale image.
    gray=(x[0,0]*std[0,0,0,0]+mean[0,0,0,0]).clamp(0,1).numpy()
    blurred=cv2.GaussianBlur(gray,(BLUR_KERNEL,BLUR_KERNEL),sigmaX=BLUR_SIGMA,
                             sigmaY=BLUR_SIGMA,borderType=cv2.BORDER_REFLECT_101)
    b=torch.from_numpy(blurred).reshape(1,1,H,W).expand(1,3,H,W)
    return ((b-mean)/std).contiguous()


def compare_baselines():
    # Report paired per-image changes and aggregate method rankings separately.
    white=pd.read_csv(WHITE_OUT/'faithfulness_results.csv')
    blur=pd.read_csv(OUT/'faithfulness_results.csv')
    keys=['sample_index','method']
    if len(white)!=540 or len(blur)!=540:
        raise RuntimeError('Expected 540 per-method image records in each experiment.')
    columns=keys+['xai_group','predicted_class','deletion_auc','insertion_auc']
    merged=white[columns].merge(blur[columns],on=keys,validate='one_to_one',
                                suffixes=('_white','_blur'))
    if len(merged)!=540 or not merged.xai_group_white.eq(merged.xai_group_blur).all() or not merged.predicted_class_white.eq(merged.predicted_class_blur).all():
        raise RuntimeError('Baseline result identities do not match.')
    rows=[]
    for group,g in [('all',merged)]+list(merged.groupby('xai_group_white')):
        for method,d in g.groupby('method'):
            for metric in ('deletion_auc','insertion_auc'):
                w=d[metric+'_white']; b=d[metric+'_blur']
                rows.append(dict(group=group,method=method,metric=metric,n=len(d),
                                 white_mean=w.mean(),blur_mean=b.mean(),
                                 white_sd=w.std(ddof=1),blur_sd=b.std(ddof=1),
                                 mean_change_blur_minus_white=(b-w).mean()))
    save_csv(OUT/'baseline_comparison.csv',pd.DataFrame(rows))
    records=[]
    for name,d in [('white',white),('blur',blur)]:
        for metric in ('deletion_auc','insertion_auc'):
            wide=d.pivot(index='sample_index',columns='method',values=metric)
            from scipy.stats import wilcoxon
            for a,b in [('Grad-CAM++','Grad-CAM'),('Grad-CAM++','Random'),('Grad-CAM','Random')]:
                delta=(wide[b]-wide[a] if metric=='deletion_auc' else wide[a]-wide[b]).to_numpy()
                p=float(wilcoxon(delta).pvalue) if np.any(delta!=0) else 1.0
                records.append(dict(baseline=name,metric=metric,method_a=a,method_b=b,n=len(delta),
                                    mean_improvement=float(delta.mean()),median_improvement=float(np.median(delta)),
                                    wins=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum()),p_value=p))
    tests=pd.DataFrame(records)
    # Holm across 6 comparisons separately for each baseline.
    for name, g in tests.groupby('baseline'):
        idx=g.p_value.sort_values().index
        tests.loc[idx,'p_holm']=np.minimum(1,np.maximum.accumulate(tests.loc[idx,'p_value'].to_numpy()*np.arange(len(idx),0,-1)))
    save_csv(OUT/'baseline_pairwise.csv',tests)
    d=blur.drop_duplicates('sample_index')
    save_csv(OUT/'blur_baseline_by_predicted_class.csv',d.groupby('predicted_class').blur_baseline_probability.agg(['count','mean','min','max']).reset_index())


def main():
    import torch
    import torchvision
    import cv2
    from torchvision import datasets,transforms
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from tqdm import tqdm
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit',type=int,default=None,help='Maximum new samples this run.')
    parser.add_argument('--batch-size',type=int,default=4,help='CPU inference batch size; reduce if RAM is limited.')
    args=parser.parse_args()
    if args.batch_size<1 or (args.limit is not None and args.limit<1): parser.error('Positive sizes required.')
    OUT.mkdir(parents=True,exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.FileHandler(ROOT/'logs'/'08_baseline_sensitivity.log',encoding='utf-8'),logging.StreamHandler()])
    torch.manual_seed(SEED)
    s2=import_step2()
    vcfg=read_json(VER/'configuration.json'); ccfg=read_json(CAM/'configuration.json'); qcfg=read_json(QUANT/'configuration.json'); scfg=read_json(SEL/'configuration.json')
    if read_json(CAM/'generation_summary.json')['status']!='COMPLETE' or read_json(QUANT/'quantitative_summary.json')['status']!='COMPLETE' or read_json(SEL/'selection_summary.json')['status']!='COMPLETE':
        raise RuntimeError('Complete Steps 2, 4 and 5 first.')
    if read_json(WHITE_OUT/'faithfulness_summary.json')['status']!='COMPLETE':
        raise RuntimeError('Complete the original white-baseline experiment first.')
    white_cfg=read_json(WHITE_OUT/'configuration.json')
    h=digest(s2.CKPT)
    if any(c['checkpoint_sha256']!=h for c in (vcfg,ccfg,qcfg)) or digest(VER/'test_predictions.csv')!=ccfg['predictions_sha256']:
        raise RuntimeError('Checkpoint or prediction file changed.')
    if not ccfg['eigen_smooth'] or ccfg['aug_smooth'] or ccfg['target_layer']!='features[-1]':
        raise RuntimeError('Unexpected Step 2 CAM settings.')
    if ccfg['grad_cam']!=importlib.metadata.version('grad-cam') or ccfg['torch']!=str(torch.__version__) or ccfg['torchvision']!=str(torchvision.__version__):
        raise RuntimeError('Software versions differ from Step 2. Use the same environment.')
    if digest(QUANT/'quantitative_xai_results.csv')!=scfg['source_sha256']:
        raise RuntimeError('Step 4 results changed since sample selection.')
    tf=transforms.Compose([transforms.Resize((H,W)),transforms.Grayscale(num_output_channels=3),transforms.ToTensor(),transforms.Normalize(s2.MEAN,s2.STD)])
    ds=datasets.ImageFolder(s2.TEST,transform=tf)
    manifest=hashlib.sha256()
    for path,label in ds.samples:
        p=Path(path); st=p.stat(); manifest.update(json.dumps([p.relative_to(s2.TEST).as_posix(),label,st.st_size,st.st_mtime_ns]).encode())
    if len(ds)!=5412 or ds.class_to_idx!=ccfg['class_to_idx'] or manifest.hexdigest()!=ccfg['dataset_manifest_sha256']:
        raise RuntimeError('Test dataset or class mapping changed.')
    pred=s2.read_predictions(ds,read_json(VER/'verification_summary.json'))
    path=SEL/'selected_180_samples.csv'
    sel=pd.read_csv(path)
    if len(sel)!=180 or sel.sample_index.duplicated().any() or len(sel.groupby('xai_group'))!=6 or not sel.groupby('xai_group').size().eq(30).all():
        raise ValueError('Expected 180 distinct samples in six groups of 30.')
    map_index=pd.read_csv(CAM/'activation_map_index.csv').set_index('sample_index',verify_integrity=True)
    if digest(CAM/'activation_map_index.csv')!=qcfg['activation_index_sha256']:
        raise RuntimeError('Activation index changed after Step 4.')
    map_hash=hashlib.sha256()
    # Order across groups so --limit 6 checks one sample from every group.
    sel=sel.sort_values(['group_rank','xai_group'])
    for row in sel.itertuples(index=False):
        i=int(row.sample_index); rel,t,p,c=pred[i]; m=map_index.loc[i]
        if (row.image_path,int(row.true_label),int(row.predicted_label))!=(rel,t,p) or abs(float(row.confidence)-c)>1e-8 or row.map_path!=m.map_path or int(row.correct)!=int(t==p):
            raise RuntimeError(f'Selected sample identity mismatch: {i}')
        map_hash.update(json.dumps([i,row.map_path,digest(ROOT/row.map_path)]).encode())
    config={'version':1,'checkpoint_sha256':h,'dataset_manifest_sha256':manifest.hexdigest(),'selection_sha256':digest(path),
            'selected_maps_sha256':map_hash.hexdigest(),'method':METHODS,'grid':list(GRID),'steps':STEPS,'seed':SEED,'random_repeats':RANDOM_REPEATS,
            'baseline':'Gaussian blur','blur_sigma':BLUR_SIGMA,'blur_kernel':BLUR_KERNEL,'blur_border':'reflect101','opencv':cv2.__version__,'white_results_sha256':digest(WHITE_OUT/'faithfulness_results.csv'),'target':'fixed original predicted class','ranking':'mean block attribution; seeded random tie breaks; all-zero maps flagged and ranked by ties',
            'auc':'trapezoidal integral against actual image-area fraction','eigen_smooth':True,'aug_smooth':False,'batch_size':args.batch_size,
            'device':'cpu','torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'grad_cam':ccfg['grad_cam'],
            'numpy':np.__version__,'python':platform.python_version()}
    for key in ('checkpoint_sha256','dataset_manifest_sha256','selection_sha256','selected_maps_sha256','method','grid','steps','seed','random_repeats','target','ranking','auc','eigen_smooth','aug_smooth','torch','torchvision','grad_cam'):
        if white_cfg[key]!=config[key]: raise RuntimeError(f'Original white-baseline setting differs: {key}')
    cp=OUT/'configuration.json'; db=OUT/'faithfulness.sqlite3'
    if cp.exists():
        if read_json(cp)!=config: raise RuntimeError('Inputs/settings changed. Archive Step 8 results before changing configuration.')
    elif db.exists(): raise RuntimeError('Existing database lacks configuration.')
    else: save_json(cp,config)
    model=s2.load_model()
    ids=make_grid(); n=GRID[0]*GRID[1]
    mean=torch.tensor(s2.MEAN).reshape(1,3,1,1); std=torch.tensor(s2.STD).reshape(1,3,1,1)
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS faithfulness(sample_index INTEGER PRIMARY KEY,record TEXT NOT NULL)'); conn.commit()
        done={r[0] for r in conn.execute('SELECT sample_index FROM faithfulness')}
        if not done.issubset(set(sel.sample_index)): raise RuntimeError('Invalid saved sample indices.')
        pending=sel[~sel.sample_index.isin(done)]
        if args.limit is not None: pending=pending.head(args.limit)
        logging.info('Saved %s/180 samples; processing %s new samples.',len(done),len(pending))
        try:
            for row in tqdm(pending.itertuples(index=False),total=len(pending),desc='Blur sensitivity (CPU)',unit='image'):
                i=int(row.sample_index); rel,t,target,conf=pred[i]; img,label=ds[i]; x=img.unsqueeze(0)
                if label!=t: raise ValueError('Dataset label mismatch.')
                with torch.inference_mode():
                    probs=model(x).softmax(dim=1)[0]; original=float(probs[target]); predicted=int(probs.argmax())
                if predicted!=target or abs(original-conf)>1e-4: raise RuntimeError(f'Prediction mismatch at {i}.')
                with GradCAM(model=model,target_layers=[model.features[-1]]) as cam:
                    with torch.enable_grad():
                        grad=cam(input_tensor=x,targets=[ClassifierOutputTarget(target)],eigen_smooth=True,aug_smooth=False)[0]
                plus=np.load(ROOT/row.map_path,allow_pickle=False)
                rng=np.random.default_rng(np.random.SeedSequence([SEED,i])); tie=rng.permutation(n)
                orders={'Grad-CAM++':[rank_map(plus,ids,tie)],'Grad-CAM':[rank_map(grad,ids,tie)],'Random':[rng.permutation(n) for _ in range(RANDOM_REPEATS)]}
                # Blur the original grayscale image in unnormalized [0,1] space.
                baseline = make_blurred_baseline(x,mean,std)
                with torch.inference_mode():
                    base_prob=float(model(baseline).softmax(dim=1)[0,target])
                rec={'sample_index':i,'image_path':rel,'xai_group':row.xai_group,'true_class':row.true_class,'predicted_class':row.predicted_class,
                     'correct':int(row.correct),'confidence':conf,'original_probability':original,'blur_baseline_probability':base_prob,'gradcam_zero_map':int(grad.max()==0),
                     'gradcamplusplus_zero_map':int(plus.max()==0),'methods':{}}
                for method,rs in orders.items():
                    rec['methods'][method]=[curves(model,x,baseline,target,r,ids,args.batch_size,original,base_prob) for r in rs]
                conn.execute('INSERT INTO faithfulness VALUES (?,?)',(i,json.dumps(rec,allow_nan=False))); conn.commit()
        finally:
            summary=export(conn)
        if summary['status']=='COMPLETE':
            compare_baselines()
        print(json.dumps(summary,indent=2)); print('Results:',OUT)


if __name__=='__main__':
    try: main()
    except KeyboardInterrupt:
        print('\nInterrupted; completed sample results are saved. Rerun the same command to resume.'); raise SystemExit(130)
    except Exception:
        logging.exception('Faithfulness evaluation failed.'); raise
