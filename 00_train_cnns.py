"""RECONSTRUCTED end-to-end six-CNN training/evaluation pipeline.
Based on reported hyperparameters, not the original training source. New
checkpoints and results stay separate from the archived verified experiment.
"""
import argparse
import csv
import hashlib
import platform
import random
from pathlib import Path
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from tqdm import tqdm
from scripts.pipeline_common import ROOT, PROCESSED, EXPECTED, verify_counts, save_json, sha256

NAMES=('AlexNet','MobileNetV2','GoogLeNet','ResNet50','DenseNet121','EfficientNet-B0')
H,W=237,1263
MEAN,STD=(.485,.456,.406),(.229,.224,.225)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def make_model(name, pretrained):
    # DEFAULT weights and unspecified implementation decisions are recorded in config.
    choices={
        'AlexNet':(models.alexnet,models.AlexNet_Weights.DEFAULT),
        'MobileNetV2':(models.mobilenet_v2,models.MobileNet_V2_Weights.DEFAULT),
        'GoogLeNet':(models.googlenet,models.GoogLeNet_Weights.DEFAULT),
        'ResNet50':(models.resnet50,models.ResNet50_Weights.DEFAULT),
        'DenseNet121':(models.densenet121,models.DenseNet121_Weights.DEFAULT),
        'EfficientNet-B0':(models.efficientnet_b0,models.EfficientNet_B0_Weights.DEFAULT)}
    builder,weights=choices[name]; kw={'weights':weights if pretrained else None}
    if name=='DenseNet121':kw['memory_efficient']=True
    if name=='GoogLeNet':
        # Preserve torchvision's pretrained input transform; only main head used.
        kw.update(transform_input=True,aux_logits=pretrained,init_weights=False)
    m=builder(**kw)
    if name == 'EfficientNet-B0':
        m.classifier[0] = nn.Dropout(p=0.5, inplace=True)
    if name in ('AlexNet','MobileNetV2','EfficientNet-B0'):
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,2)
    elif name=='DenseNet121':m.classifier=nn.Linear(m.classifier.in_features,2)
    else:
        m.fc=nn.Linear(m.fc.in_features,2)
        if name=='GoogLeNet':m.aux_logits=False;m.aux1=None;m.aux2=None
    for v in m.parameters():v.requires_grad_(True)
    return m, str(weights)


def dataset(data,split):
    ts=[transforms.Resize((H,W)),transforms.Grayscale(num_output_channels=3)]
    if split=='train':ts.append(transforms.RandomApply([transforms.RandomRotation(2,fill=255)],p=.3))
    ts.extend([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    ds=datasets.ImageFolder(Path(data)/split,transform=transforms.Compose(ts))
    if ds.class_to_idx!={'female':0,'male':1}:raise ValueError(f'Unexpected mapping {ds.class_to_idx}')
    return ds


def manifest(ds):
    # content hash, names and labels: stable across moves of the dataset root.
    base=Path(ds.root); h=hashlib.sha256()
    for f,y in tqdm(ds.samples,desc='Dataset manifest',leave=False):
        h.update(f'{Path(f).relative_to(base).as_posix()}\t{y}\t{sha256(f)}\n'.encode())
    return h.hexdigest()


def loader(ds,batch,workers,device,seed,shuffle):
    g=torch.Generator().manual_seed(seed)
    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=workers,pin_memory=device.type=='cuda',generator=g)


def atomic_torch(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp);tmp.replace(path)


def write_history(path,history):
    if not history:return
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    tmp.replace(path)


def predict(m,dl,device):
    m.eval();loss=0.;ys=[];ps=[]
    with torch.inference_mode():
        for x,y in tqdm(dl,desc='Evaluation',leave=False):
            x,y=x.to(device),y.to(device);z=m(x)
            loss+=nn.functional.cross_entropy(z,y,reduction='sum').item()
            ys.extend(y.cpu().tolist());ps.extend(z.argmax(1).cpu().tolist())
    p,r,f,_=precision_recall_fscore_support(ys,ps,average='weighted',zero_division=0)
    cm=confusion_matrix(ys,ps,labels=[0,1]).tolist()
    return {'samples':len(ys),'accuracy_percent':100*float(accuracy_score(ys,ps)),'loss':loss/len(ys),'weighted_precision':float(p),'weighted_recall':float(r),'weighted_f1':float(f),'errors':sum(a!=b for a,b in zip(ys,ps)),'confusion_matrix':cm}


def train_epoch(m,dl,opt,scaler,device,accum,amp):
    m.train();opt.zero_grad(set_to_none=True);total=correct=group_n=0;loss_sum=0.
    for i,(x,y) in enumerate(tqdm(dl,desc='Training',leave=False),1):
        x,y=x.to(device),y.to(device)
        with torch.autocast(device_type=device.type,enabled=amp):
            z=m(x);loss=nn.functional.cross_entropy(z,y,reduction='sum')
        scaler.scale(loss).backward();n=len(y);group_n+=n;total+=n
        loss_sum+=loss.detach().item();correct+=(z.argmax(1)==y).sum().item()
        if i%accum==0 or i==len(dl):
            scaler.unscale_(opt)
            # Exact sample-mean gradient, including final partial accumulation group.
            for param in m.parameters():
                if param.grad is not None:param.grad.div_(group_n)
            scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True);group_n=0
    return loss_sum/total,100*correct/total


def train(name,a,device,train_ds,val_ds,hashes):
    folder=a.run_dir/name;folder.mkdir(parents=True,exist_ok=True)
    last=folder/'last_checkpoint.pth';best=folder/'best_model.pth';cfgpath=folder/'configuration.json'
    set_seed(a.seed)
    m,weights=make_model(name,pretrained=not last.exists());m=m.to(device)
    batch,accum=(12,2) if name=='DenseNet121' else (20,1)
    amp=name=='DenseNet121' and device.type=='cuda'
    cfg={'implementation':'reconstructed','model':name,'seed':a.seed,'epochs':a.epochs,'batch_size':batch,'accumulation':accum,'amp':amp,'dense_memory_efficient':name=='DenseNet121','device':str(device),'workers':a.workers,'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'python':platform.python_version(),'weights':weights,'learning_rate':1e-4,'weight_decay':1e-4,'min_lr':a.min_lr,'scheduler_factor':.5,'scheduler_patience':3,'early_stopping_patience':a.early_stopping_patience,'manifest_sha256':hashes,'class_to_idx':train_ds.class_to_idx,'rotation_fill':255,'rotation_interpolation':'torchvision default nearest','googlenet_aux_heads':False,'checkpoint_selection':'maximum validation accuracy (first tie)','input_size_hw':[H,W]}
    import json
    if cfgpath.exists() and json.loads(cfgpath.read_text())!=cfg:raise ValueError(f'Configuration changed: {folder}; use a fresh --run-dir.')
    if not cfgpath.exists():save_json(cfgpath,cfg)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=3,min_lr=a.min_lr)
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    history=[];best_acc=-1.;best_epoch=0;start=1
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=True)
        if state['configuration']!=cfg:raise ValueError('Resume configuration mismatch')
        m.load_state_dict(state['model_state_dict']);opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
        history=state['history'];start=state['epoch']+1;best_acc=state['best_accuracy'];best_epoch=state['best_epoch'];write_history(folder/'history.csv',history)
        if not best.is_file():raise FileNotFoundError(best)
        if state.get('finished'):
            save_json(folder/'training_summary.json',{'implementation':'reconstructed','best_validation_accuracy_percent':best_acc,'best_epoch':best_epoch,'checkpoint_sha256':sha256(best)})
            print(name,'already completed');return
    elif best.exists():raise ValueError(f'Best exists without last checkpoint: {folder}; investigate interrupted run.')
    for epoch in range(start,a.epochs+1):
        set_seed(a.seed+epoch)
        dl=loader(train_ds,batch,a.workers,device,a.seed+epoch,True)
        vl=loader(val_ds,batch,a.workers,device,a.seed,False)
        tr_loss,tr_acc=train_epoch(m,dl,opt,scaler,device,accum,amp)
        val=predict(m,vl,device);sched.step(val['loss'])
        if val['accuracy_percent']>best_acc:
            best_acc=val['accuracy_percent'];best_epoch=epoch
            atomic_torch(best,{'model_state_dict':m.state_dict(),'class_to_idx':train_ds.class_to_idx,'validation_accuracy_percent':best_acc,'epoch':epoch,'configuration':cfg})
        history.append({'epoch':epoch,'train_loss':tr_loss,'train_accuracy_percent':tr_acc,'validation_loss':val['loss'],'validation_accuracy_percent':val['accuracy_percent'],'learning_rate_next_epoch':opt.param_groups[0]['lr'],'best_validation_accuracy_percent':best_acc})
        finished=epoch==a.epochs or bool(a.early_stopping_patience and epoch-best_epoch>=a.early_stopping_patience)
        atomic_torch(last,{'model_state_dict':m.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,'history':history,'best_accuracy':best_acc,'best_epoch':best_epoch,'configuration':cfg,'finished':finished})
        write_history(folder/'history.csv',history)
        print(name,history[-1],flush=True)
        if finished:break
    save_json(folder/'training_summary.json',{'implementation':'reconstructed','best_validation_accuracy_percent':best_acc,'best_epoch':best_epoch,'checkpoint_sha256':sha256(best)})


def evaluate(name,a,device,ds):
    folder=a.run_dir/name;best=folder/'best_model.pth'
    if not best.exists():raise FileNotFoundError(best)
    st=torch.load(best,map_location='cpu',weights_only=True)
    if st.get('class_to_idx')!=ds.class_to_idx or st.get('configuration',{}).get('model')!=name:raise ValueError('Checkpoint identity/mapping mismatch')
    m,_=make_model(name,False);m.load_state_dict(st['model_state_dict'],strict=True);m=m.to(device)
    result=predict(m,loader(ds,8,a.workers,device,a.seed,False),device)
    result.update(model=name,validation_accuracy_percent=st['validation_accuracy_percent'],checkpoint_sha256=sha256(best),implementation='reconstructed',test_manifest_sha256=manifest(ds))
    save_json(folder/'test_summary.json',result);print(name,result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['train','test'],default='train')
    p.add_argument('--model',choices=['all',*NAMES],default='all')
    p.add_argument('--data',type=Path,default=PROCESSED)
    p.add_argument('--run-dir',type=Path,default=ROOT/'checkpoints'/'reconstructed_training')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--min-lr',type=float,default=0.)
    p.add_argument('--early-stopping-patience',type=int,default=0,help='0 disables; original exact patience unavailable.')
    a=p.parse_args();a.run_dir=a.run_dir.resolve()
    if a.epochs<1 or a.workers<0 or a.early_stopping_patience<0 or not 0<=a.min_lr<=1e-4:p.error('Invalid training settings')
    if a.run_dir==ROOT/'models' or ROOT/'models' in a.run_dir.parents:raise ValueError('Do not write reconstructed models into the original checkpoint folder.')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    names=NAMES if a.model=='all' else [a.model]
    if a.phase=='train':
        verify_counts(a.data,('train','val'));td,vd=dataset(a.data,'train'),dataset(a.data,'val');hashes={'train':manifest(td),'val':manifest(vd)}
        for name in names:train(name,a,device,td,vd,hashes)
    else:
        verify_counts(a.data,('test',));ds=dataset(a.data,'test');results=[evaluate(n,a,device,ds) for n in names]
        if a.model=='all':
            save_json(a.run_dir/'comparative_test_results.json',results)
            rows=[{k:v for k,v in r.items() if k!='confusion_matrix'} for r in results]
            write_history(a.run_dir/'comparative_test_results.csv',rows)

if __name__=='__main__':main()
