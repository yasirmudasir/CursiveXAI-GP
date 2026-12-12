"""Step 9: publication figures, LaTeX tables, and updated Grad-CAM++ panels.
Run in the project root (or scripts/). No training or inference is required.
Use --summary-only to skip local dataset/activation-map visualizations.
Use --flat-input for a directory containing the exported CSV files (see README).
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
if ROOT.name.lower() == 'scripts':
    ROOT = ROOT.parent
METHODS = ['Grad-CAM++', 'Grad-CAM', 'Random']
BASELINES = ['White', 'Gaussian']
METRICS = {'handwriting_occupancy':'HO','handwriting_span':'HS',
           'foreground_attribution_ratio':'FAR','foreground_attribution_enrichment':'FAE',
           'normalized_activation_entropy':'NAE',
           **{f'activation_coverage_{t}':f'AC {t/100:.1f}' for t in (30,50,70)},
           **{f'foreground_activation_coverage_{t}':f'FAC {t/100:.1f}' for t in (30,50,70)}}
H,W=237,1263
N=180

def load(root, flat, stage, name, alternate=None):
    p = flat/(alternate or name) if flat else root/'results'/stage/name
    if not p.is_file():
        raise FileNotFoundError(p)
    return pd.read_csv(p)

def save(fig, out, name):
    fig.tight_layout(pad=0.8)
    fig.savefig(out/f'{name}.png',dpi=600,bbox_inches='tight',pad_inches=.05)
    fig.savefig(out/f'{name}.svg',bbox_inches='tight',pad_inches=.05)
    plt.close(fig)

def curve_data(df):
    # Actual pixel fractions differ slightly because blocks have different sizes.
    # Interpolate each replicate separately; then average random replicates per image.
    grid=np.linspace(0,1,21)
    rows=[]
    if set(df.method)!=set(METHODS): raise ValueError('Unexpected curve methods')
    for (i,m,r), g in df.groupby(['sample_index','method','replicate']):
        g=g.sort_values('fraction'); x=g.fraction.to_numpy()
        if len(x)!=21 or not np.isclose(x[0],0) or not np.isclose(x[-1],1) or np.any(np.diff(x)<=0):
            raise ValueError(f'Incomplete curve: {i}, {m}, {r}')
        for col in ['deletion_probability','insertion_probability']:
            y=g[col].to_numpy()
            if not np.isfinite(y).all() or not ((y>=0)&(y<=1)).all(): raise ValueError('Invalid probabilities')
            rows.append(pd.DataFrame({'sample_index':i,'method':m,'replicate':r,'metric':col,'fraction':grid,'probability':np.interp(grid,x,y)}))
    data=pd.concat(rows,ignore_index=True)
    counts=df[['sample_index','method','replicate']].drop_duplicates().groupby(['sample_index','method']).size()
    if len(counts)!=N*3 or not all(v==(3 if m=='Random' else 1) for (i,m),v in counts.items()):
        raise ValueError('Unexpected image/replicate counts')
    return data.groupby(['sample_index','method','metric','fraction'],as_index=False).probability.mean()

def validate_auc(df):
    if df.duplicated(['sample_index','method']).any() or len(df)!=N*3 or set(df.method)!=set(METHODS):
        raise ValueError('Unexpected faithfulness results')
    sets=[set(df[df.method.eq(m)].sample_index) for m in METHODS]
    if any(len(s)!=N or s!=sets[0] for s in sets): raise ValueError('Unpaired results')
    if not np.isfinite(df[['deletion_auc','insertion_auc']]).all().all(): raise ValueError('Nonfinite AUC')
    return sets[0]

def table(out, name, caption, label, headers, rows, spec):
    lines=[r'\begin{table*}[!htbp]',r'\centering',r'\small',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\setlength{\tabcolsep}{4pt}',r'\renewcommand{\arraystretch}{1.15}',r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}'+spec+'}',r'\hline',' & '.join(r'\textbf{'+x+'}' for x in headers)+r' \\',r'\hline']
    lines+=[' & '.join(map(str,row))+r' \\' for row in rows]
    lines += [r'\hline',r'\end{tabular*}',r'\end{table*}']
    (out/f'{name}.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def pformat(p):
    a,b=f'{p:.2e}'.split('e'); return f'${a}\\times 10^{{{int(b)}}}$'

def summaries(root,flat,figdir,tabdir):
    read=lambda stage,name,alt=None:load(root,flat,stage,name,alt)
    aucs={b:read(stage,'faithfulness_results.csv',alt) for b,stage,alt in [('White','06_faithfulness',None),('Gaussian','08_baseline_sensitivity','faithfulness_results(1).csv')]}
    ids={b:validate_auc(d) for b,d in aucs.items()}
    if ids['White']!=ids['Gaussian']: raise ValueError('Baseline sample sets differ')
    mean_curves=[]
    for b,stage,alt in [('White','06_faithfulness',None),('Gaussian','08_baseline_sensitivity','perturbation_curves(1).csv')]:
        c=read(stage,'perturbation_curves.csv',alt)
        if set(c.sample_index)!=ids[b]: raise ValueError('Curves and AUC sample IDs differ')
        curves=curve_data(c)
        avg=curves.groupby(['method','metric','fraction'],as_index=False).probability.mean()
        avg['baseline']=b; mean_curves.append(avg)
        for metric in ('deletion','insertion'):
            fig,ax=plt.subplots(figsize=(3.55,2.85))
            for m,ls in zip(METHODS,['-','--',':']):
                g=avg[(avg.method==m)&(avg.metric==metric+'_probability')]
                ax.plot(g.fraction*100,g.probability,label=m,linestyle=ls,linewidth=1.55)
            ax.set(xlabel='Image area '+('replaced' if metric=='deletion' else 'restored')+' (%)',ylabel='Mean predicted-class probability',xlim=(0,100),ylim=(0,1.03))
            ax.legend(loc='best',fontsize=8,frameon=False); ax.grid(alpha=.18)
            save(fig,figdir,f'{b.lower()}_{metric}_curve')
    pd.concat(mean_curves).to_csv(tabdir/'mean_perturbation_curves.csv',index=False)
    # Individual-image AUC distributions, rather than bar error bars that could exceed [0,1].
    for metric in ('deletion','insertion'):
        fig,ax=plt.subplots(figsize=(6.8,3.0))
        data=[aucs[b].loc[aucs[b].method.eq(m),metric+'_auc'].to_numpy() for b in BASELINES for m in METHODS]
        positions=[1,2,3,5,6,7]
        ax.boxplot(data,positions=positions,widths=.65,showfliers=False,showmeans=True)
        ax.set_xticks(positions, ['Grad-CAM++','Grad-CAM','Random']*2,rotation=16,ha='right')
        ax.set(ylabel=f'{metric.title()} AUC',ylim=(0,1.08));ax.grid(axis='y',alpha=.18)
        ax.text(2,1.035,'White',ha='center',fontsize=10);ax.text(6,1.035,'Gaussian',ha='center',fontsize=10)
        save(fig,figdir,f'{metric}_auc_distributions')
    rows=[]
    for m in METHODS:
        row=[m]
        for metric in ('deletion_auc','insertion_auc'):
            for b in BASELINES:
                x=aucs[b].loc[aucs[b].method.eq(m),metric]
                row.append(f'{x.mean():.4f} $\\pm$ {x.std(ddof=1):.4f}')
        rows.append(row)
    table(tabdir,'faithfulness_auc','Comparative faithfulness under white and Gaussian-blurred replacement (mean $\\pm$ SD; $n=180$ per method).','tab:faithfulness_auc', ['Method','White Del. $\\downarrow$','Blur Del. $\\downarrow$','White Ins. $\\uparrow$','Blur Ins. $\\uparrow$'],rows,'lcccc')
    gs=read('04_quantitative_spatial_analysis','group_statistics.csv')
    g=gs[gs.group.eq('all')].set_index('metric')
    if not (g.group_n==5412).all(): raise ValueError('Incomplete spatial results')
    rows=[]
    for key,label in METRICS.items():
        s=g.loc[key]; rows.append([label,str(int(s.valid_n)),f'{s["mean"]:.4f}',f'{s.sd:.4f}',f'{s["median"]:.4f}',f'[{s.q1:.4f}, {s.q3:.4f}]'])
    table(tabdir,'spatial_summary','Image-level spatial attribution statistics on the held-out test set ($n=5,412$).','tab:spatial_summary',['Metric','Valid $n$','Mean','SD','Median','[Q1, Q3]'],rows,'lccccc')
    fig,ax=plt.subplots(figsize=(3.55,2.85)); t=[.3,.5,.7]; x=np.arange(3)
    for j,(key,label) in enumerate([('activation_coverage','Image area (AC)'),('foreground_activation_coverage','Handwriting (FAC)')]):
        means=[100*g.loc[f'{key}_{k}','mean'] for k in (30,50,70)]
        ax.bar(x+(j-.5)*.34,means,width=.34,label=label)
    ax.set_xticks(x,[f'{a:.1f}' for a in t]);ax.set(xlabel='Normalized activation threshold',ylabel='Mean coverage (%)');ax.legend(frameon=False,fontsize=8);ax.grid(axis='y',alpha=.18)
    save(fig,figdir,'activation_threshold_coverage')
    spatial=read('07_statistical_analysis','spatial_correct_vs_incorrect.csv'); spatial=spatial[spatial.group.eq('all')].set_index('metric').loc[list(METRICS)]
    conf=read('07_statistical_analysis','confidence_correlations.csv');conf=conf[conf.group.eq('all')].set_index('metric').loc[list(METRICS)]
    for frame,col,name,xlab in [(spatial,'cliffs_delta','spatial_correctness_effect_sizes',"Cliff's delta (correct vs. incorrect)"),(conf,'rho','confidence_attribution_correlations','Spearman correlation with confidence')]:
        fig,ax=plt.subplots(figsize=(3.55,3.5));ys=np.arange(len(frame));ax.barh(ys,frame[col].to_numpy());ax.set_yticks(ys,[METRICS[k] for k in frame.index]);ax.invert_yaxis();ax.axvline(0,linewidth=.7);ax.set(xlabel=xlab,xlim=(-1,1));ax.grid(axis='x',alpha=.18);save(fig,figdir,name)
    rows=[]
    for key,s in spatial.iterrows():
        rows.append([METRICS[key],f'{s.mean_correct:.4f}',f'{s.mean_incorrect:.4f}',f'{s.cliffs_delta:.4f}',pformat(s.p_holm)])
    table(tabdir,'correctness_comparison','Spatial attribution by correctness (5,248 correct and 164 incorrect predictions).','tab:spatial_correctness',['Metric','Correct mean','Incorrect mean',"Cliff's $\\delta$",'Holm $p$'],rows,'lcccc')
    corr=read('07_statistical_analysis','spatial_correlation_matrix.csv').set_index('metric')
    keys=['confidence',*METRICS]; arr=corr.loc[keys,keys].to_numpy();names=['Conf.',*METRICS.values()]
    fig,ax=plt.subplots(figsize=(6.8,5.8));im=ax.imshow(arr,vmin=-1,vmax=1);ax.set_xticks(range(len(keys)),names,rotation=45,ha='right');ax.set_yticks(range(len(keys)),names)
    for i in range(len(keys)):
        for j in range(len(keys)):
            rgb=im.cmap(im.norm(arr[i,j]))[:3]; lum=np.dot(rgb,[.2126,.7152,.0722]);ax.text(j,i,f'{arr[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if lum<.5 else 'black')
    fig.colorbar(im,ax=ax,label='Spearman correlation',fraction=.046,pad=.03);save(fig,figdir,'spatial_correlation_heatmap')
    pw=read('08_baseline_sensitivity','baseline_pairwise.csv'); rows=[]
    for _,s in pw.iterrows():
        rows.append([s.baseline.title(),s.metric.replace('_auc','').title(),f'{s.method_a} vs. {s.method_b}',f'{s.mean_improvement:.4f}',pformat(s.p_holm)])
    table(tabdir,'faithfulness_pairwise','Paired faithfulness comparisons (Holm-adjusted within each baseline).','tab:faithfulness_pairwise',['Baseline','Metric','Comparison','Mean improvement','Holm $p$'],rows,'lllcc')
    return ids['White']

def font(size):
    for name in ('DejaVuSans.ttf','arial.ttf'):
        try:return ImageFont.truetype(name,size)
        except OSError:pass
    return ImageFont.load_default()

def overlays(root,out,ids):
    sel=pd.read_csv(root/'results'/'05_structured_samples'/'selected_180_samples.csv')
    if len(sel)!=N or sel.sample_index.duplicated().any() or set(sel.sample_index)!=ids or not (sel.groupby('xai_group').size()==30).all(): raise ValueError('Selected samples do not match faithfulness results')
    dest=out/'selected_180';dest.mkdir(parents=True,exist_ok=True)
    test=root/'dataset'/'8. PHTI Median3x3 Processed'/'test'
    records=[]; panels={}
    for row in sel.itertuples(index=False):
        p=test/row.image_path; a=np.load(root/row.map_path,allow_pickle=False)
        if a.shape!=(H,W) or not np.isfinite(a).all() or a.min()<0 or a.max()>1.00001: raise ValueError(f'Bad map for {row.sample_index}')
        img=Image.open(p).convert('RGB').resize((W,H),Image.Resampling.BILINEAR).convert('L').convert('RGB')
        # Display only: fixed colormap and activation-weighted opacity; no metric changes.
        original=np.asarray(img,dtype=float)/255.; heat=plt.get_cmap()(a)[...,:3]; opacity=.60*a[...,None]
        blend=Image.fromarray(np.uint8(np.clip((original*(1-opacity)+heat*opacity)*255,0,255)))
        panel=Image.new('RGB',(W,2*H+148),'white'); d=ImageDraw.Draw(panel); f=font(36); small=font(30)
        condition = str(row.xai_group).split('_',1)[1]
        pretty = {'correct_high_confidence':'Correct / high confidence','correct_low_confidence':'Correct / low confidence','incorrect_high_confidence':'Incorrect / high confidence'}[condition]
        title=f'{pretty} | #{row.sample_index} | rank {row.group_rank}'
        d.text((8,5),title,font=f,fill='black')
        d.text((8,49),f'Actual: {row.true_class} | Predicted: {row.predicted_class} | Confidence: {row.confidence:.8f}',font=small,fill='black')
        panel.paste(img,(0,92));panel.paste(blend,(0,92+H+10))
        d.text((8,92+2*H+12),'Original (top); Grad-CAM++ overlay (bottom)',font=small,fill='black')
        path=dest/f'{row.xai_group}_{int(row.group_rank):02d}_{int(row.sample_index):06d}.png'
        panel.save(path,dpi=(600,600));records.append({'sample_index':row.sample_index,'group':row.xai_group,'rank':row.group_rank,'file':path.relative_to(out).as_posix()})
        if row.group_rank==1:panels[row.xai_group]=panel
    # Fixed rank 1, not chosen after looking at the overlays.
    for cls in ('female','male'):
        ps=[panels[f'{cls}_{c}'] for c in ('correct_high_confidence','correct_low_confidence','incorrect_high_confidence')]
        # Include a normalized activation color key beneath the montage.
        canvas=Image.new('RGB',(W,sum(p.height for p in ps)+110),'white'); y=0
        for p in ps:canvas.paste(p,(0,y));y+=p.height
        grad=np.tile(np.linspace(0,1,W-160),(35,1)); colors=np.uint8(plt.get_cmap()(grad)[...,:3]*255)
        canvas.paste(Image.fromarray(colors),(80,y+8));d=ImageDraw.Draw(canvas);d.text((80,y+50),'0',font=font(32),fill='black');d.text((W-95,y+50),'1',font=font(32),fill='black');d.text((W//2-180,y+50),'Normalized attribution',font=font(32),fill='black')
        canvas.save(out/f'{cls}_gradcam_conditions.png',dpi=(600,600))
    pd.DataFrame(records).to_csv(out/'visualization_index.csv',index=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--flat-input',type=Path);p.add_argument('--out',type=Path);p.add_argument('--summary-only',action='store_true');args=p.parse_args()
    root=args.root.resolve();out=(args.out or root/'results'/'09_publication_outputs').resolve()
    figdir=out/'figures';tabdir=out/'tables';figdir.mkdir(parents=True,exist_ok=True);tabdir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'svg.fonttype':'none'})
    ids=summaries(root,args.flat_input,figdir,tabdir)
    if not args.summary_only:overlays(root,figdir,ids)
    summary={'status':'COMPLETE','aggregate_figures':len(list(figdir.glob('*.svg'))),'overlay_generation':'skipped' if args.summary_only else '180 selected panels and two representative montages','notes':['Curve lines are image-level means on a common interpolated pixel-fraction grid. Random rankings averaged per image first.','AUC boxplots show median, quartiles and mean; outlier markers suppressed for readability.','Spatial and faithfulness inference is image-level and protocol-specific.','Rank 1 of each preselected group is used in manuscript montages.']}
    (out/'publication_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Saved publication outputs:',out);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
