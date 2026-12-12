"""RECONSTRUCTED: build the PHTI 70/15/15 partitions from authoritative metadata.
No random split. Explicitly configure actual column names and label values.
The original metadata and original partitioning script were not available.
"""
import argparse
import shutil
from collections import Counter
from pathlib import Path
import pandas as pd
from scripts.pipeline_common import ROOT, RAW_SPLIT, EXPECTED, EXTENSIONS, sha256, save_json, verify_counts


def relative_path(value):
    s = str(value).strip().replace('\\', '/')
    p = Path(s)
    if not s or p.is_absolute() or '..' in p.parts or ':' in s or p.suffix.lower() not in EXTENSIONS:
        raise ValueError(f'Expected a relative image path, got {value!r}')
    return p.as_posix()


def read_metadata(path, sheet):
    if path.suffix.lower() in ('.xlsx', '.xlsm'):
        return pd.read_excel(path, sheet_name=sheet, dtype=str, keep_default_na=False)
    if path.suffix.lower() in ('.csv', '.tsv'):
        return pd.read_csv(path, sep='\t' if path.suffix.lower()=='.tsv' else ',', dtype=str, keep_default_na=False, encoding='utf-8-sig')
    raise ValueError('Provide CSV, TSV or XLSX metadata (convert other formats without changing assignments).')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--raw-root', type=Path, required=True)
    p.add_argument('--output', type=Path, default=RAW_SPLIT)
    p.add_argument('--sheet', default=None, help='Excel sheet name; default first sheet')
    p.add_argument('--path-column', default='image_path')
    p.add_argument('--label-column', default='gender')
    p.add_argument('--split-column', default='split')
    p.add_argument('--female-value', default='female')
    p.add_argument('--male-value', default='male')
    p.add_argument('--train-value', default='train')
    p.add_argument('--val-value', default='val')
    p.add_argument('--test-value', default='test')
    p.add_argument('--validation-list', type=Path, help='Optional authoritative list of paths, one per line, to move from metadata test to validation; never generated randomly. Use only if this reproduces the original partition assignment.')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    raw, out = a.raw_root.resolve(), a.output.resolve()
    if not raw.is_dir() or raw == out or raw in out.parents or out in raw.parents:
        raise ValueError('Raw root and output must be separate, existing raw root required.')
    df = read_metadata(a.metadata, a.sheet if a.sheet is not None else 0)
    cols = [a.path_column, a.label_column, a.split_column]
    if not all(c in df.columns for c in cols):
        raise ValueError(f'Metadata columns {list(df.columns)} do not match {cols}. Supply actual names using CLI options.')
    norm = lambda x: str(x).strip().casefold()
    labels = {norm(a.female_value): 'female', norm(a.male_value): 'male'}
    splits = {norm(a.train_value): 'train', norm(a.val_value): 'val', norm(a.test_value): 'test'}
    if len(labels)!=2 or len(splits)!=3:
        raise ValueError('Label and partition mappings must be distinct.')
    val_list = set()
    if a.validation_list:
        lines = [relative_path(x) for x in a.validation_list.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
        if len(set(lines)) != len(lines):
            raise ValueError('Duplicate validation-list path.')
        val_list = set(lines)
    seen, seen_source, destinations, moved = set(), set(), set(), set()
    counts = Counter(); plan = []
    for name, label, split in df[cols].itertuples(index=False, name=None):
        rel = relative_path(name)
        if rel in seen: raise ValueError(f'Duplicate metadata image assignment: {rel}')
        seen.add(rel)
        cls, part = labels.get(norm(label)), splits.get(norm(split))
        if cls is None or part is None: raise ValueError(f'Unknown label or split: {rel}: {label!r}, {split!r}')
        if rel in val_list:
            if part != 'test': raise ValueError(f'Validation override must refer to an original test assignment: {rel}')
            part = 'val'; moved.add(rel)
        src = (raw / rel).resolve()
        if raw not in src.parents or not src.is_file(): raise FileNotFoundError(src)
        if src in seen_source: raise ValueError(f'Same resolved source assigned more than once: {src}')
        seen_source.add(src)
        dst = out/part/cls/Path(rel).name
        key = str(dst).casefold()
        if key in destinations: raise ValueError(f'Output filename collision: {dst}. Preserve unique names in metadata before proceeding.')
        destinations.add(key); counts[part,cls] += 1
        plan.append((src,dst))
    if moved != val_list: raise ValueError('Validation list contains paths not found in metadata.')
    expected = Counter({(s,c): n for s, d in EXPECTED.items() for c,n in d.items()})
    if counts != expected: raise ValueError(f'Counts {dict(counts)} differ from {dict(expected)}. Check the original assignments, never randomly fill missing validation.')
    # Reject pre-existing extra files before copying; safe to resume identical files.
    if out.exists():
        extras = [x for x in out.rglob('*') if x.is_file() and x.suffix.lower() in EXTENSIONS and str(x).casefold() not in destinations]
        if extras: raise ValueError(f'Output contains unexpected images (first: {extras[0]}). Choose a fresh directory.')
    print('Validated original assignment counts:', EXPECTED)
    if a.dry_run: return
    for src,dst in plan:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if sha256(dst)!=sha256(src): raise ValueError(f'Existing output differs: {dst}')
            continue
        tmp = dst.with_suffix(dst.suffix+'.tmp')
        shutil.copyfile(src,tmp); tmp.replace(dst)
    verify_counts(out)
    save_json(out/'partition_preparation.json', {'status':'COMPLETE','implementation':'reconstructed','metadata_sha256':sha256(a.metadata),'validation_list_sha256':sha256(a.validation_list) if a.validation_list else None,'counts':EXPECTED,'columns':cols,'label_values':labels,'split_values':splits,'assignment_source':'authoritative metadata; explicit validation list if supplied','note':'Matching counts alone does not establish exact original sample membership or writer independence.'})
    print('Partition preparation complete:', out)

if __name__ == '__main__': main()
