"""RECONSTRUCTED: reproduce reported sequential PHTI preprocessing.
Input is the raw metadata-based split; never run on already processed images.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from scripts.pipeline_common import RAW_SPLIT, PROCESSED, EXPECTED, EXTENSIONS, image_paths, verify_counts, save_json

W,H = 1263,237


def preprocess(image):
    if image is None or image.ndim!=3 or image.shape[2]!=3: raise ValueError('Expected decoded BGR image.')
    h,w = image.shape[:2]
    if w<=20: raise ValueError('Image too narrow for 10-pixel crop on each side.')
    crop = image[:,10:w-10]
    h,w = crop.shape[:2]
    if h>H or w>W: raise ValueError(f'Cropped size {w}x{h} exceeds canvas; no stretching or silent clipping.')
    canvas = np.full((H,W,3),255,np.uint8)
    y=(H-h)//2
    canvas[y:y+h,:w] = crop
    gray = cv2.cvtColor(canvas,cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(gray)
    bright = np.clip(enhanced.astype(np.float32)+0.18*255,0,255).astype(np.uint8)
    return cv2.medianBlur(bright,3)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=RAW_SPLIT)
    p.add_argument('--output',type=Path,default=PROCESSED)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args(); src,dst=a.input.resolve(),a.output.resolve()
    if src==dst or src in dst.parents or dst in src.parents: raise ValueError('Input and output must be separate directories.')
    verify_counts(src)
    plan=[]; seen=set()
    for s,classes in EXPECTED.items():
        for c in classes:
            for f in image_paths(src/s/c):
                target=dst/s/c/f.relative_to(src/s/c).with_suffix('.png')
                key=str(target).casefold()
                if key in seen: raise ValueError(f'Output name collision: {target}')
                seen.add(key); plan.append((f,target))
    if dst.exists():
        extras=[f for f in dst.rglob('*') if f.is_file() and f.suffix.lower() in EXTENSIONS and str(f).casefold() not in seen]
        if extras: raise ValueError(f'Unexpected image in output: {extras[0]}; use a fresh directory.')
    if a.dry_run:
        print(f'{len(plan)} images planned. No images written.'); return
    for f,target in tqdm(plan,desc='Preprocessing'):
        image=cv2.imread(str(f),cv2.IMREAD_COLOR)
        try: result=preprocess(image)
        except Exception as e: raise ValueError(f'{f}: {e}') from e
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            old=cv2.imread(str(target),cv2.IMREAD_GRAYSCALE)
            if old is None or not np.array_equal(old,result): raise ValueError(f'Existing processed image differs: {target}; do not overwrite original data.')
            continue
        ok,enc=cv2.imencode('.png',result)
        if not ok: raise OSError(f'Could not encode {target}')
        tmp=target.with_suffix('.png.tmp'); tmp.write_bytes(enc.tobytes()); tmp.replace(target)
    verify_counts(dst)
    save_json(dst/'preprocessing_configuration.json',{'implementation':'reconstructed','counts':EXPECTED,'crop_each_lateral_px':10,'canvas_width_height':[W,H],'alignment':'vertical center, left','grayscale':'BGR2GRAY','clahe_clip':2.0,'clahe_grid':[8,8],'brightness_add':0.18*255,'brightness_rounding':'truncate after clipping','median_kernel':3,'output_format':'lossless PNG','opencv':cv2.__version__})
    print('Complete:',dst)

if __name__=='__main__': main()
