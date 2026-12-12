"""CursiveXAI-GP: verify the existing EfficientNet-B0 checkpoint.
Run from the project root or its scripts/ folder. No training or CAM generation.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import logging
import platform
import sqlite3
import random
from collections import Counter

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, classification_report)
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if ROOT.name.lower() == 'scripts':
    ROOT = ROOT.parent
DATA = ROOT / 'dataset' / '8. PHTI Median3x3 Processed'
CKPT = ROOT / 'models' / 'best_model.pth'
OUT = ROOT / 'results' / '01_model_verification'
HEIGHT, WIDTH = 237, 1263
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
EXPECTED_COUNTS = {'female': 2685, 'male': 2727}
EXPECTED_CM = [[2594, 91], [73, 2654]]  # Female, Male order
SEED = 42


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def load_model(device, trusted):
    try:
        checkpoint = torch.load(CKPT, map_location='cpu', weights_only=True)
    except Exception as exc:
        if not trusted:
            raise RuntimeError('Safe checkpoint loading failed. If best_model.pth is your own trusted file, rerun with --trusted-checkpoint. Original error: ' + str(exc)) from exc
        checkpoint = torch.load(CKPT, map_location='cpu', weights_only=False)
    logging.info('Checkpoint keys: %s', list(checkpoint.keys())[:30] if isinstance(checkpoint, dict) else type(checkpoint).__name__)
    mapping = None
    if isinstance(checkpoint, dict):
        for key in ('class_to_idx', 'class_mapping'):
            v = checkpoint.get(key)
            if isinstance(v, dict) and all(isinstance(k, str) and isinstance(i, int) for k, i in v.items()):
                mapping = v
                break
        state = checkpoint
        for key in ('model_state_dict', 'state_dict', 'model', 'model_state', 'model_weights', 'net'):
            v = checkpoint.get(key)
            if isinstance(v, (dict, nn.Module)):
                state = v
                break
    else:
        state = checkpoint
    if isinstance(state, nn.Module):
        state = state.state_dict()
    if not isinstance(state, dict) or not state or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise ValueError('Unrecognized checkpoint structure; inspect the original training code.')
    cleaned = {}
    for key, value in state.items():
        while key.startswith(('module.', 'model.', '_orig_mod.')):
            key = key.split('.', 1)[1]
        if key in cleaned:
            raise ValueError('Duplicate checkpoint key after prefix removal: ' + key)
        cleaned[key] = value
    weight = cleaned.get('classifier.1.weight')
    if weight is None or tuple(weight.shape) != (2, 1280):
        raise ValueError('Expected the paper\'s two-logit EfficientNet-B0 head (2 x 1280). Inspect original training code; do not silently change the architecture.')
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(1280, 2)
    model.load_state_dict(cleaned, strict=True)
    return model.to(device).eval(), mapping


class IndexedImages(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, i):
        x, y = self.dataset[i]
        return x, y, i


def export_csv(conn, name):
    path = OUT / name
    tmp = path.with_suffix('.csv.tmp')
    cur = conn.execute('SELECT * FROM predictions ORDER BY sample_index')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow([d[0] for d in cur.description])
        w.writerows(cur)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['auto','cpu','cuda'], default='cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--trusted-checkpoint', action='store_true', help='Permit pickle loading ONLY for a checkpoint you created and trust.')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    for folder in ('scripts','results','activation_maps','foreground_masks','visualizations','figures','logs','checkpoints'):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', handlers=[logging.FileHandler(ROOT/'logs'/'01_verify_model.log', encoding='utf-8'), logging.StreamHandler()])
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if not CKPT.is_file():
        raise FileNotFoundError(CKPT)
    if not (DATA/'test').is_dir():
        raise FileNotFoundError(DATA/'test')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable.')
    transform = transforms.Compose([transforms.Resize((HEIGHT, WIDTH)), transforms.Grayscale(num_output_channels=3), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    ds = datasets.ImageFolder(DATA/'test', transform=transform)
    names = {name.casefold(): name for name in ds.classes}
    counts = {name.casefold(): int(Counter(ds.targets)[idx]) for name, idx in ds.class_to_idx.items()}
    logging.info('Test class mapping: %s; counts: %s', ds.class_to_idx, counts)
    if counts != EXPECTED_COUNTS:
        raise ValueError(f'Test counts differ from the paper: {counts}; expected {EXPECTED_COUNTS}.')
    model, ckpt_mapping = load_model(device, args.trusted_checkpoint)
    if ckpt_mapping is not None and {k.casefold():v for k,v in ckpt_mapping.items()} != {k.casefold():v for k,v in ds.class_to_idx.items()}:
        raise ValueError(f'Checkpoint class mapping {ckpt_mapping} differs from test mapping {ds.class_to_idx}.')
    train_mapping = None
    if (DATA/'train').is_dir():
        train_mapping = datasets.ImageFolder(DATA/'train').class_to_idx
        if train_mapping != ds.class_to_idx:
            raise ValueError('Training and test ImageFolder mappings differ.')
    # Manifest prevents mixing resumed predictions from different checkpoints or datasets.
    manifest = hashlib.sha256()
    for path, target in ds.samples:
        p = Path(path); s = p.stat()
        manifest.update(json.dumps([p.relative_to(DATA/'test').as_posix(), target, s.st_size, s.st_mtime_ns]).encode())
    cfg = {'checkpoint_sha256': sha256(CKPT), 'dataset_manifest_sha256':manifest.hexdigest(), 'class_to_idx':ds.class_to_idx,'checkpoint_class_mapping':ckpt_mapping, 'train_folder_mapping':train_mapping, 'counts':counts, 'image_height':HEIGHT,'image_width':WIDTH,'mean':MEAN,'std':STD,'grayscale':True,'seed':SEED,'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'python':platform.python_version(),'device':str(device),'batch_size':args.batch_size}
    cfg = json.loads(json.dumps(cfg))
    config_path = OUT/'configuration.json'
    db_path = OUT/'predictions.sqlite3'
    if config_path.exists():
        if json.loads(config_path.read_text(encoding='utf-8')) != cfg:
            raise RuntimeError('Configuration changed. Back up or rename results/01_model_verification before starting a new run.')
    elif db_path.exists():
        raise RuntimeError('Existing prediction database has no configuration. Back it up before proceeding.')
    else:
        save_json(config_path,cfg)
    logging.info('Device: %s; test images: %d',device,len(ds))
    conn = sqlite3.connect(db_path)
    try:
        conn.execute('CREATE TABLE IF NOT EXISTS predictions (sample_index INTEGER PRIMARY KEY, relative_path TEXT NOT NULL, true_index INTEGER NOT NULL, predicted_index INTEGER NOT NULL, true_label TEXT NOT NULL, predicted_label TEXT NOT NULL, confidence REAL NOT NULL, probability_female REAL NOT NULL, probability_male REAL NOT NULL, correct INTEGER NOT NULL, loss REAL NOT NULL)')
        conn.commit()
        done = {r[0] for r in conn.execute('SELECT sample_index FROM predictions')}
        pending = [i for i in range(len(ds)) if i not in done]
        loader = DataLoader(Subset(IndexedImages(ds), pending), batch_size=args.batch_size, shuffle=False, num_workers=0)
        fi, mi = ds.class_to_idx[names['female']], ds.class_to_idx[names['male']]
        try:
            with torch.inference_mode(), tqdm(total=len(ds), initial=len(done), desc='Verifying test images', unit='image') as bar:
                for x,y,indices in loader:
                    logits = model(x.to(device)); y = y.to(device)
                    probabilities = logits.softmax(dim=1)
                    losses = nn.functional.cross_entropy(logits,y,reduction='none')
                    if not torch.isfinite(probabilities).all() or not torch.isfinite(losses).all():
                        raise ValueError('Non-finite model outputs.')
                    p = probabilities.cpu().numpy(); loss = losses.cpu().numpy()
                    for j, i in enumerate(indices.tolist()):
                        pred = int(p[j].argmax()); truth = int(ds.targets[i])
                        path = Path(ds.samples[i][0]).relative_to(DATA/'test').as_posix()
                        conn.execute('INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?,?)',(i,path,truth,pred,ds.classes[truth],ds.classes[pred],float(p[j,pred]),float(p[j,fi]),float(p[j,mi]),int(pred==truth),float(loss[j])))
                        conn.commit()  # Each completed image is durable.
                        bar.update(1)
        finally:
            export_csv(conn,'test_predictions.csv')
        rows = list(conn.execute('SELECT true_index,predicted_index,loss FROM predictions ORDER BY sample_index'))
        if len(rows) != len(ds):
            raise RuntimeError('Incomplete evaluation; rerun the same command to resume.')
        true, pred, losses = zip(*rows)
        cm = confusion_matrix(true,pred,labels=[fi,mi]).tolist()
        precision,recall,f1,_ = precision_recall_fscore_support(true,pred,average='weighted',zero_division=0)
        verified = cm == EXPECTED_CM
        summary = {'status':'PASS' if verified else 'MISMATCH','test_samples':len(rows),'accuracy_percent':100*float(accuracy_score(true,pred)),'weighted_precision':float(precision),'weighted_recall':float(recall),'weighted_f1':float(f1),'mean_cross_entropy':float(np.mean(losses)),'correct':int(sum(t==p for t,p in zip(true,pred))),'incorrect':int(sum(t!=p for t,p in zip(true,pred))),'confusion_matrix_order':['Female','Male'],'confusion_matrix':cm,'expected_confusion_matrix':EXPECTED_CM,'classification_report':classification_report(true,pred,labels=[fi,mi],target_names=['Female','Male'],output_dict=True,zero_division=0),'note':'Matching aggregate metrics does not establish exact per-image agreement with original predictions or writer-independent splits.'}
        save_json(OUT/'verification_summary.json',summary)
        with (OUT/'confusion_matrix.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['actual/predicted','Female','Male']);w.writerows([['Female',*cm[0]],['Male',*cm[1]]])
        print(json.dumps({k:v for k,v in summary.items() if k!='classification_report'},indent=2))
        if not verified:
            raise SystemExit('MISMATCH: Do not start XAI. Check original checkpoint, preprocessing, class mapping and test split.')
        print('PASS: aggregate confusion matrix reproduced. Review summary before starting XAI.')
    finally:
        conn.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted. Committed predictions are preserved. Rerun the same command to resume.')
        raise SystemExit(130)
    except Exception:
        logging.exception('Verification failed. Completed predictions remain saved.')
        raise
