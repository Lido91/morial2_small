"""Discovery / sanity-check script for the Moirai2 pipeline.

Walks the same paths run_all_datasets.sh would walk, applies the same
subject-discovery logic prepare_dataset.py uses, and reports per-dataset
status without running any training or writing files.

For each candidate dataset directory it reports:
  * mapped short name (e.g. ROSHAMBO_processed -> roshambo)
  * number of subject subdirs discovered (subject* OR any subdir with train_emg.npy/X_train.npy)
  * n_channels, n_classes (from stats.json if present, else inferred from train .npy)
  * presence of train/val/test EMG + label files in the first subject
  * estimated total #samples in train/val/test across all subjects
  * any blocker that would cause run_pipeline.sh to fail

Usage:
  python check_datasets.py
  TIANHAO_ROOT=/data/hwu/tianhao_data PATTERN='*_processed' python check_datasets.py
  python check_datasets.py --verbose       # also dumps per-subject sample counts
  python check_datasets.py --json out.json # save full report
"""
import argparse
import fnmatch
import glob
import json
import os
import sys
import traceback


ARCHIVE_EXTS = ('.tar.gz', '.tgz', '.tar', '.gz', '.zip', '.tar.bz2', '.tar.xz', '.7z', '.rar')
SYSTEM_DIRS = {'__MACOSX', '$RECYCLE.BIN', 'System Volume Information'}

EMG_NAMES = ('train_emg.npy', 'X_train.npy')
EMG_GLOBS = ('train_emg_*.npy', 'X_train_*.npy', 'train_PPGs_*.npy')
LBL_NAMES = ('train_labels.npy', 'y_train.npy')
LBL_GLOBS = ('train_labels_*.npy', 'y_train_*.npy', 'train_*_*.npy')


def looks_like_subject(p):
    if not os.path.isdir(p):
        return False
    for n in EMG_NAMES:
        if os.path.exists(os.path.join(p, n)):
            return True
    for pat in EMG_GLOBS:
        if glob.glob(os.path.join(p, pat)):
            return True
    return False


def discover_subjects(src_root):
    """Mirror prepare_dataset.discover_subjects: subject* glob, fall back to content."""
    if not os.path.isdir(src_root):
        return []
    candidates = sorted(os.listdir(src_root))
    by_pattern = [d for d in candidates
                  if fnmatch.fnmatch(d, 'subject*') and os.path.isdir(os.path.join(src_root, d))]
    if by_pattern:
        return by_pattern
    return [d for d in candidates if looks_like_subject(os.path.join(src_root, d))]


def find_split(sub_dir, split, kind):
    if kind == 'emg':
        names = [f'{split}_emg.npy', f'X_{split}.npy']
        globs = [f'{split}_emg_*.npy', f'X_{split}_*.npy', f'{split}_PPGs_*.npy']
    else:
        names = [f'{split}_labels.npy', f'y_{split}.npy']
        globs = [f'{split}_labels_*.npy', f'y_{split}_*.npy']
    for n in names:
        p = os.path.join(sub_dir, n)
        if os.path.exists(p):
            return p
    for g in globs:
        hits = sorted(glob.glob(os.path.join(sub_dir, g)))
        if hits:
            return hits[0]
    return None


def load_meta(sub_dir):
    p = os.path.join(sub_dir, 'stats.json')
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def infer_n_channels(arr):
    import numpy as np
    if arr.dtype == object or (arr.ndim == 1 and isinstance(arr[0], np.ndarray)):
        first = np.asarray(arr[0])
        if first.ndim == 1:
            return 1
        return int(min(first.shape))
    if arr.ndim == 2:
        return 1
    if arr.ndim == 3:
        return int(min(arr.shape[1], arr.shape[2]))
    return None


def count_samples(path):
    """Cheap sample count: load with mmap and read len of first axis."""
    import numpy as np
    try:
        a = np.load(path, mmap_mode='r', allow_pickle=False)
        return int(a.shape[0])
    except (ValueError, OSError):
        try:
            a = np.load(path, allow_pickle=True)
            return int(len(a))
        except Exception:
            return None


def inspect_dataset(src_dir):
    """Returns a dict with status/info for one dataset directory."""
    import re
    import numpy as np
    raw_name = os.path.basename(src_dir.rstrip('/'))
    name = re.sub(r'_processed$', '', raw_name, flags=re.IGNORECASE).lower()

    info = {
        'raw_name': raw_name,
        'name': name,
        'src_dir': src_dir,
        'status': 'OK',
        'reasons': [],
        'n_subjects': 0,
        'subjects_preview': [],
        'n_channels': None,
        'n_classes': None,
        'meta_source': None,
        'splits_present_first_subj': {},
        'totals': {'train': 0, 'val': 0, 'test': 0},
        'per_subject_samples': {},
        'split_85': {'id': 0, 'ood': 0},
        'split_90': {'id': 0, 'ood': 0},
    }

    if any(raw_name.endswith(e) for e in ARCHIVE_EXTS):
        info['status'] = 'SKIP'
        info['reasons'].append('archive file (not a directory)')
        return info

    if raw_name in SYSTEM_DIRS or raw_name.startswith('.'):
        info['status'] = 'SKIP'
        info['reasons'].append('system/hidden directory')
        return info

    if not os.path.isdir(src_dir):
        info['status'] = 'SKIP'
        info['reasons'].append('not a directory')
        return info

    subs = discover_subjects(src_dir)
    info['n_subjects'] = len(subs)
    info['subjects_preview'] = subs[:5]
    if not subs:
        info['status'] = 'FAIL'
        info['reasons'].append('no subject-like subdirs found (need subject*/ OR */train_emg.npy OR */X_train.npy)')
        return info

    # Splits resulting from the standard 85/90 subject splits
    n = len(subs)
    n_85 = max(1, min(n - 1 if n > 1 else n, int(round(n * 0.85))))
    n_90 = max(1, min(n - 1 if n > 1 else n, int(round(n * 0.90))))
    info['split_85'] = {'id': n_85, 'ood': n - n_85}
    info['split_90'] = {'id': n_90, 'ood': n - n_90}

    first_sub_dir = os.path.join(src_dir, subs[0])
    meta = load_meta(first_sub_dir)
    if 'n_channels' in meta:
        info['n_channels'] = meta['n_channels']
        info['meta_source'] = 'stats.json'
    if 'n_classes' in meta:
        info['n_classes'] = meta['n_classes']
        if info['meta_source'] is None:
            info['meta_source'] = 'stats.json'

    # Fallback: infer from .npy
    if info['n_channels'] is None or info['n_classes'] is None:
        emg_p = find_split(first_sub_dir, 'train', 'emg')
        lbl_p = find_split(first_sub_dir, 'train', 'labels')
        if emg_p is None:
            info['status'] = 'FAIL'
            info['reasons'].append(f"no train EMG file in first subject ({subs[0]})")
            return info
        if lbl_p is None:
            info['status'] = 'FAIL'
            info['reasons'].append(f"no train label file in first subject ({subs[0]})")
            return info
        try:
            x = np.load(emg_p, allow_pickle=True)
            y = np.load(lbl_p, allow_pickle=True)
            if info['n_channels'] is None:
                info['n_channels'] = infer_n_channels(x)
            if info['n_classes'] is None:
                if y.dtype == object:
                    flat = np.concatenate([np.atleast_1d(np.asarray(v)).ravel() for v in y])
                else:
                    flat = np.asarray(y).ravel()
                info['n_classes'] = int(len(np.unique(flat)))
            info['meta_source'] = info['meta_source'] or f'inferred ({os.path.basename(emg_p)})'
        except Exception as e:
            info['status'] = 'FAIL'
            info['reasons'].append(f"failed to read first subject's npy: {e}")
            return info

    # Per-split presence + counts (across ALL subjects)
    missing_splits = []
    for split in ('train', 'val', 'test'):
        present_ct = 0
        total = 0
        for s in subs:
            sd = os.path.join(src_dir, s)
            ep = find_split(sd, split, 'emg')
            if ep is None:
                continue
            present_ct += 1
            n_samp = count_samples(ep)
            if n_samp is not None:
                total += n_samp
                info['per_subject_samples'].setdefault(s, {})[split] = n_samp
        info['totals'][split] = total
        first_present = find_split(first_sub_dir, split, 'emg') is not None
        info['splits_present_first_subj'][split] = first_present
        if present_ct == 0:
            missing_splits.append(split)

    if missing_splits:
        info['status'] = 'FAIL'
        info['reasons'].append(f"missing splits across all subjects: {missing_splits}")

    if info['n_channels'] is None:
        info['status'] = 'FAIL'
        info['reasons'].append('cannot determine n_channels')
    if info['n_classes'] is None:
        info['status'] = 'FAIL'
        info['reasons'].append('cannot determine n_classes')

    return info


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=os.environ.get('TIANHAO_ROOT', '/data/hwu/tianhao_data'),
                   help='Where to look for *_processed/ dataset dirs (env: TIANHAO_ROOT)')
    p.add_argument('--pattern', default=os.environ.get('PATTERN', '*'),
                   help='Glob pattern under --root (env: PATTERN). Default scans all '
                        'entries; archives / system dirs / non-dataset dirs are filtered out.')
    p.add_argument('--verbose', action='store_true',
                   help='Print per-subject sample counts for OK datasets')
    p.add_argument('--show-skipped', action='store_true',
                   help='Also print SKIP rows (archives, system dirs, non-dirs). Hidden by default.')
    p.add_argument('--json', default=None, help='Save full report as JSON to this path')
    args = p.parse_args()

    if not os.path.isdir(args.root):
        print(f"ERROR: --root not a directory: {args.root}", file=sys.stderr)
        sys.exit(2)

    candidates = sorted(glob.glob(os.path.join(args.root, args.pattern)))
    print(f"Scanning {args.root}/{args.pattern}")
    print(f"Found {len(candidates)} candidate path(s)\n")

    if not candidates:
        print('Nothing to do.')
        return

    reports = []
    for c in candidates:
        try:
            r = inspect_dataset(c)
        except Exception as e:
            r = {
                'raw_name': os.path.basename(c),
                'name': os.path.basename(c).replace('_processed', '').lower(),
                'src_dir': c,
                'status': 'FAIL',
                'reasons': [f'unhandled exception: {e}'],
                'traceback': traceback.format_exc(),
            }
        reports.append(r)

    # Tally + sort: OK first, then FAIL, then SKIP
    by_status = {'OK': [], 'FAIL': [], 'SKIP': []}
    for r in reports:
        by_status.setdefault(r['status'], []).append(r)
    ok, fail, skip = len(by_status['OK']), len(by_status['FAIL']), len(by_status['SKIP'])

    # Header
    header = f"{'NAME':22} {'#SUB':>4} {'CH':>4} {'CLS':>4} {'TRAIN':>7} {'VAL':>6} {'TEST':>6}  85(id/ood)  90(id/ood)  SRC      NOTES"
    print(header)
    print('─' * len(header))

    def print_ok(r):
        warnings = []
        if (r.get('split_85') or {}).get('ood', 0) == 0:
            warnings.append('no OOD@85')
        if (r.get('split_90') or {}).get('ood', 0) == 0:
            warnings.append('no OOD@90')
        if (r.get('n_classes') or 0) <= 1:
            warnings.append(f"cls={r.get('n_classes')}")
        src = (r.get('meta_source') or '').split(' ')[0]   # 'inferred' / 'stats.json'
        notes = ('⚠ ' + ', '.join(warnings)) if warnings else ''
        print(f"{r.get('name','')[:22]:22} "
              f"{r.get('n_subjects',0):>4} "
              f"{(r.get('n_channels') or '?'):>4} "
              f"{(r.get('n_classes') or '?'):>4} "
              f"{r.get('totals',{}).get('train',0):>7} "
              f"{r.get('totals',{}).get('val',0):>6} "
              f"{r.get('totals',{}).get('test',0):>6}  "
              f"{r.get('split_85',{}).get('id',0)}/{r.get('split_85',{}).get('ood',0):<8}  "
              f"{r.get('split_90',{}).get('id',0)}/{r.get('split_90',{}).get('ood',0):<8}  "
              f"{src:8} "
              f"{notes}")
        if args.verbose and r.get('per_subject_samples'):
            for sub, splits in list(r['per_subject_samples'].items())[:5]:
                print(f"  · {sub}: {splits}")
            if len(r['per_subject_samples']) > 5:
                print(f"  · ... ({len(r['per_subject_samples']) - 5} more subjects)")

    def print_fail(r):
        reasons = '; '.join(r.get('reasons', []))
        print(f"FAIL  {r.get('name','')[:30]:30}  →  {reasons}")

    # OK rows
    for r in by_status['OK']:
        print_ok(r)

    # FAIL rows
    if by_status['FAIL']:
        print()
        for r in by_status['FAIL']:
            print_fail(r)

    # SKIP rows (only if requested)
    if args.show_skipped and by_status['SKIP']:
        print()
        for r in by_status['SKIP']:
            reason = r.get('reasons', ['?'])[0]
            print(f"SKIP  {r.get('raw_name','')[:30]:30}  ({reason})")

    print('─' * len(header))
    skip_hint = '' if args.show_skipped else ' (--show-skipped to list)'
    print(f"Summary: OK={ok}  FAIL={fail}  SKIP={skip}{skip_hint}  total={len(reports)}")

    if args.json:
        with open(args.json, 'w') as f:
            json.dump(reports, f, indent=2, default=str)
        print(f"Wrote {args.json}")


if __name__ == '__main__':
    main()
