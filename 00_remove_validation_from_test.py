"""RECONSTRUCTED optional recovery of the legacy duplicated-validation test folder.
Not needed after successful metadata splitting. Default is dry run. Moves only
unique exact same-class SHA-256 matches into a backup, never deletes images.
"""
import argparse
from collections import defaultdict
from pathlib import Path
from scripts.pipeline_common import ROOT,PROCESSED,EXPECTED,image_paths,partition_counts,verify_counts,sha256,save_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=PROCESSED)
    p.add_argument('--backup',type=Path,default=ROOT/'removed_validation_images')
    p.add_argument('--apply',action='store_true')
    a=p.parse_args(); base=a.dataset.resolve(); backup=a.backup.resolve()
    if backup==base or base in backup.parents or backup in base.parents: raise ValueError('Backup must be outside dataset.')
    counts=partition_counts(base)
    if counts==EXPECTED:
        print('Counts already match expected partitions; no files moved. Run 00_audit_partitions.py.');return
    legacy={**EXPECTED,'test':{c:EXPECTED['test'][c]+EXPECTED['val'][c] for c in EXPECTED['val']}}
    if counts!=legacy: raise ValueError(f'Unexpected counts {counts}; no moves. If a previous run was interrupted, use its backup manifest to inspect and recover manually.')
    plan=[]
    for c in EXPECTED['val']:
        test=defaultdict(list); val=defaultdict(list)
        for f in image_paths(base/'test'/c): test[sha256(f)].append(f)
        for f in image_paths(base/'val'/c): val[sha256(f)].append(f)
        for h,paths in val.items():
            if len(paths)!=1 or len(test[h])!=1: raise ValueError(f'Missing/ambiguous validation copy: {c} {paths[0]}')
            f=test[h][0]; dest=backup/f.relative_to(base)
            if dest.exists(): raise FileExistsError(dest)
            plan.append({'source':str(f),'backup':str(dest),'sha256':h})
    print(f'{len(plan)} unique exact matches. Dry run: {not a.apply}.')
    if not a.apply: return
    manifest=backup/'removal_manifest.json'
    if manifest.exists(): raise FileExistsError(manifest)
    save_json(manifest,{'status':'PLANNED','moves':plan})
    import shutil
    for row in plan:
        f,d=Path(row['source']),Path(row['backup'])
        if sha256(f)!=row['sha256'] or d.exists(): raise ValueError(f'File changed since audit: {f}')
        d.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(f),str(d))
        if sha256(d)!=row['sha256']:raise OSError(f'Backup hash differs: {d}')
    verify_counts(base)
    save_json(manifest,{'status':'COMPLETE','moves':plan,'counts':EXPECTED})
    print('Complete; backup retained:', backup)

if __name__=='__main__': main()
