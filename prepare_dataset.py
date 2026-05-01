"""Dataset-independent preprocessing + Pool A concatenation for ID/OOD experiments.

Pipeline per segment (per spec):
  1. Notch (default 50 + 60 Hz, each only if below source Nyquist)
  2. Bandpass (default 20-500 Hz, upper edge clamped to source Nyquist - 1)
  3. Resample to target rate (default 1000 Hz)
  4. Per-segment per-channel z-score (instance normalization)

Use --preprocessed when source data is already filtered+resampled+z-scored
(Tianhao's *_processed/ directories). Skips steps 1-3, only re-z-scores
defensively (idempotent on already-z-scored signals) and pool-concats.

Assumed per-subject layout under --src_root:
  <src_root>/<subject>/{train,val,test}_emg.npy
  <src_root>/<subject>/{train,val,test}_labels.npy
  <src_root>/<subject>/stats.json   (optional; provides sampling_rate, n_channels)

Outputs under --out_root:
  per_subject/<subject>/{train,val,test}_emg.npy + _labels.npy + stats.json
  pool_a/{X,y}_{train,val,test}.npy + pool_summary.json
  pool_summary.json (top-level: pool A/B subject lists)

Pool B subjects stay per-subject under per_subject/ — used directly for OOD eval.

Examples:
  # ROSHAMBO (8 ch @ 200 Hz source)
  python prepare_dataset.py \\
      --src_root /data/hwu/tianhao_data/ROSHAMBO_processed \\
      --out_root /data/hwu/workspace/Moirai2/data_processed/roshambo \\
      --n_channels 8

  # CapgMyo (16 ch @ 1000 Hz source)
  python prepare_dataset.py \\
      --src_root /data/hwu/tianhao_data/CapgMyo_DBa_processed \\
      --out_root /data/hwu/workspace/Moirai2/data_processed/capgmyo \\
      --n_channels 16
"""
import argparse
import fnmatch
import json
import os

import numpy as np
from scipy import signal


# ─────────── filtering primitives (operate along last axis) ───────────

def apply_notch(x, freq, fs, q):
    b, a = signal.iirnotch(w0=freq, Q=q, fs=fs)
    return signal.filtfilt(b, a, x, axis=-1)


def apply_bandpass(x, low, high, fs, order=4):
    sos = signal.butter(order, [low, high], btype='band', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, x, axis=-1)


def resample_to(x, src_rate, tgt_rate):
    if src_rate == tgt_rate:
        return x
    from math import gcd
    g = gcd(int(src_rate), int(tgt_rate))
    up, down = int(tgt_rate // g), int(src_rate // g)
    return signal.resample_poly(x, up, down, axis=-1)


def process_segment(s, src_rate, tgt_rate, bp_low, bp_high, notch_freqs, notch_q):
    """Apply full pipeline to one (C, W) segment. Returns (C, W_out) float32."""
    for f0 in notch_freqs:
        if f0 < src_rate / 2.0:
            s = apply_notch(s, f0, src_rate, notch_q)
    s = apply_bandpass(s, bp_low, bp_high, src_rate)
    s = resample_to(s, src_rate, tgt_rate)
    mean = s.mean(axis=-1, keepdims=True)
    std = s.std(axis=-1, keepdims=True)
    s = (s - mean) / (std + 1e-8)
    return s.astype(np.float32)


# ─────────── I/O helpers ───────────

def load_segments(path, n_channels):
    """Return a list of (C, W) float64 segments with C == n_channels."""
    a = np.load(path, allow_pickle=True)

    if a.dtype == object or (a.ndim == 1 and isinstance(a[0], np.ndarray)):
        raw = [np.asarray(s) for s in a]
    elif a.ndim == 3:
        if a.shape[1] == n_channels:
            raw = [a[i] for i in range(a.shape[0])]
        elif a.shape[2] == n_channels:
            raw = [a[i].T for i in range(a.shape[0])]
        else:
            raise ValueError(f"{path}: 3D shape {a.shape} has no axis matching n_channels={n_channels}")
    else:
        raise ValueError(f"{path}: unsupported shape {a.shape}, dtype {a.dtype}")

    out = []
    for s in raw:
        if s.ndim != 2:
            raise ValueError(f"{path}: per-segment ndim={s.ndim}, expected 2 (C, W)")
        if s.shape[0] == n_channels:
            pass
        elif s.shape[1] == n_channels:
            s = s.T
        else:
            raise ValueError(f"{path}: per-segment shape {s.shape} has no axis matching n_channels={n_channels}")
        out.append(s.astype(np.float64))
    return out


def load_labels(path):
    y = np.load(path, allow_pickle=True)
    if y.dtype == object:
        flat = []
        for yi in y:
            arr = np.asarray(yi)
            if arr.ndim == 0:
                flat.append(int(arr.item()))
            else:
                flat.extend(arr.flatten().astype(np.int64).tolist())
        return np.array(flat, dtype=np.int64)
    return y.astype(np.int64)


def pad_right_to(x, w_target):
    """(N, C, W) -> (N, C, w_target) right-padded with zeros."""
    n, c, w = x.shape
    if w == w_target:
        return x
    out = np.zeros((n, c, w_target), dtype=x.dtype)
    out[:, :, :w] = x
    return out


# ─────────── per-subject processing ───────────

def _looks_like_subject_dir(p):
    """A subject dir is any directory containing at least one train_emg/X_train npy."""
    if not os.path.isdir(p):
        return False
    for name in ('train_emg.npy', 'X_train.npy'):
        if os.path.exists(os.path.join(p, name)):
            return True
    # Glob fallbacks (mimic-style, posture-style)
    import glob as _g
    for pat in ('train_emg_*.npy', 'X_train_*.npy', 'train_PPGs_*.npy'):
        if _g.glob(os.path.join(p, pat)):
            return True
    return False


def discover_subjects(src_root, pattern):
    """First try fnmatch pattern (e.g. 'subject*'). If nothing matches,
    fall back to content-based detection: any subdir with a train_emg.npy."""
    candidates = sorted(os.listdir(src_root))
    by_pattern = [d for d in candidates
                  if os.path.isdir(os.path.join(src_root, d))
                  and fnmatch.fnmatch(d, pattern)]
    if by_pattern:
        return by_pattern
    # Fallback: any subdir that *looks like* a subject dir
    by_content = [d for d in candidates
                  if _looks_like_subject_dir(os.path.join(src_root, d))]
    if by_content:
        print(f"  [discover_subjects] '{pattern}' matched 0 dirs; "
              f"fell back to content detection → {len(by_content)} subjects "
              f"(e.g. {by_content[:3]}...)")
    return by_content


def _find_split_files(sub_dir, split, kind):
    """kind in {'emg', 'labels'}. Returns the .npy path for split=train/val/test, or None."""
    import glob as _g
    if kind == 'emg':
        candidates = [
            f'{split}_emg.npy',
            f'X_{split}.npy',
        ]
        glob_patterns = [f'{split}_emg_*.npy', f'X_{split}_*.npy', f'{split}_PPGs_*.npy']
    else:  # labels
        candidates = [
            f'{split}_labels.npy',
            f'y_{split}.npy',
        ]
        # train_labels_grasp.npy etc.
        glob_patterns = [f'{split}_labels_*.npy', f'y_{split}_*.npy']
    for c in candidates:
        p = os.path.join(sub_dir, c)
        if os.path.exists(p):
            return p
    for pat in glob_patterns:
        hits = sorted(_g.glob(os.path.join(sub_dir, pat)))
        if hits:
            return hits[0]
    return None


def read_subject_meta(sub_dir):
    p = os.path.join(sub_dir, 'stats.json')
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def infer_n_channels_from_npy(sub_dir):
    """Inspect train EMG .npy (any naming) to guess n_channels. Returns None on failure."""
    p = _find_split_files(sub_dir, 'train', 'emg')
    if p is None:
        return None
    a = np.load(p, allow_pickle=True)
    if a.dtype == object or (a.ndim == 1 and isinstance(a[0], np.ndarray)):
        first = np.asarray(a[0])
        if first.ndim == 2:
            return int(min(first.shape))   # smaller dim is channels
        return 1
    if a.ndim == 3:
        return int(min(a.shape[1], a.shape[2]))
    if a.ndim == 2:
        return 1
    return None


def process_subject(sub, src_root, out_root, n_channels, src_rate_arg,
                    tgt_rate, bp_low_arg, bp_high_arg, notch_freqs, notch_q,
                    splits=('train', 'val', 'test'), preprocessed=False):
    src_dir = os.path.join(src_root, sub)
    out_dir = os.path.join(out_root, 'per_subject', sub)
    os.makedirs(out_dir, exist_ok=True)

    meta = read_subject_meta(src_dir)

    if preprocessed:
        # Source data is assumed to already be filtered + resampled to tgt_rate.
        # We only re-stack into (N, C, W) and (defensively) re-z-score per segment.
        src_rate = tgt_rate
        bp_high = bp_high_arg
        summary = {
            'subject': sub,
            'src_sampling_rate': src_rate,
            'tgt_sampling_rate': tgt_rate,
            'bandpass_hz': 'preprocessed (skipped)',
            'notch_hz': 'preprocessed (skipped)',
            'normalization': 'per-segment per-channel z-score (defensive re-apply)',
            'n_channels': n_channels,
            'n_classes': meta.get('n_classes'),
            'label_map': meta.get('label_map'),
            'splits': {},
            'mode': 'preprocessed',
        }
    else:
        src_rate = float(src_rate_arg if src_rate_arg is not None else meta.get('sampling_rate'))
        if not src_rate:
            raise ValueError(f"{sub}: source rate not given (missing --src_rate and no sampling_rate in stats.json)")

        bp_high = min(bp_high_arg, src_rate / 2.0 - 1.0)
        if bp_high <= bp_low_arg:
            raise ValueError(f"{sub}: source rate {src_rate} Hz too low for bandpass [{bp_low_arg}, {bp_high_arg}]")

        summary = {
            'subject': sub,
            'src_sampling_rate': src_rate,
            'tgt_sampling_rate': tgt_rate,
            'bandpass_hz': [bp_low_arg, bp_high],
            'notch_hz': list(notch_freqs),
            'normalization': 'per-segment per-channel z-score',
            'n_channels': n_channels,
            'n_classes': meta.get('n_classes'),
            'label_map': meta.get('label_map'),
            'splits': {},
        }

    for split in splits:
        emg_p = _find_split_files(src_dir, split, 'emg')
        lbl_p = _find_split_files(src_dir, split, 'labels')
        if emg_p is None or lbl_p is None:
            raise FileNotFoundError(
                f"{sub}/{split}: cannot find EMG/label files in {src_dir}. "
                f"(emg={emg_p}, lbl={lbl_p})")
        segs = load_segments(emg_p, n_channels)
        y = load_labels(lbl_p)
        if len(segs) != len(y):
            raise ValueError(f"{sub}/{split}: emg N={len(segs)} vs labels N={len(y)}")

        if preprocessed:
            # Skip notch + bandpass + resample. Defensive z-score (idempotent on already-z-scored signals).
            processed = []
            for s in segs:
                mean = s.mean(axis=-1, keepdims=True)
                std = s.std(axis=-1, keepdims=True)
                processed.append(((s - mean) / (std + 1e-8)).astype(np.float32))
        else:
            processed = [process_segment(s, src_rate, tgt_rate, bp_low_arg, bp_high, notch_freqs, notch_q)
                         for s in segs]
        widths = [p.shape[1] for p in processed]
        if len(set(widths)) == 1:
            x = np.stack(processed, axis=0)
        else:
            w_max = max(widths)
            print(f"  [{sub}/{split}] variable post-resample widths {min(widths)}..{w_max} — right-padding with zeros")
            x = np.zeros((len(processed), n_channels, w_max), dtype=np.float32)
            for i, p in enumerate(processed):
                x[i, :, :p.shape[1]] = p

        np.save(os.path.join(out_dir, f'{split}_emg.npy'), x)
        np.save(os.path.join(out_dir, f'{split}_labels.npy'), y)

        per_class = {int(c): int((y == c).sum()) for c in np.unique(y)}
        summary['splits'][split] = {'shape': list(x.shape), 'class_counts': per_class}
        print(f"  [{sub}/{split}] -> {x.shape} ({x.dtype})  per-class={per_class}")

    with open(os.path.join(out_dir, 'stats.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    return summary


# ─────────── Pool A concat ───────────

def build_pool_concat(per_sub_root, pool_subjects, pool_name, out_root,
                      splits=('train', 'val', 'test')):
    out_dir = os.path.join(out_root, f'pool_{pool_name}')
    os.makedirs(out_dir, exist_ok=True)
    summary = {'pool': pool_name, 'subjects': pool_subjects, 'splits': {}}

    for split in splits:
        xs, ys = [], []
        for sub in pool_subjects:
            sd = os.path.join(per_sub_root, sub)
            xs.append(np.load(os.path.join(sd, f'{split}_emg.npy')))
            ys.append(np.load(os.path.join(sd, f'{split}_labels.npy')))
        w_max = max(x.shape[2] for x in xs)
        xs = [pad_right_to(x, w_max) for x in xs]
        X = np.concatenate(xs, axis=0)
        Y = np.concatenate(ys, axis=0)
        np.save(os.path.join(out_dir, f'X_{split}.npy'), X)
        np.save(os.path.join(out_dir, f'y_{split}.npy'), Y)
        per_class = {int(c): int((Y == c).sum()) for c in np.unique(Y)}
        summary['splits'][split] = {'shape': list(X.shape), 'class_counts': per_class}
        print(f"  [pool_{pool_name}/{split}] X={X.shape}  y={Y.shape}  per-class={per_class}  (padded to W={w_max})")

    with open(os.path.join(out_dir, 'pool_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote pool_{pool_name} -> {out_dir}")


def split_pools(subjects, pool_a_ratio):
    n_a = max(1, int(round(len(subjects) * pool_a_ratio)))
    n_a = min(n_a, len(subjects) - 1) if len(subjects) > 1 else n_a
    return subjects[:n_a], subjects[n_a:]


# ─────────── CLI ───────────

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src_root', required=True, help='Dataset source root (contains per-subject subdirs)')
    p.add_argument('--out_root', required=True, help='Output root for per_subject/ + pool_a/')
    p.add_argument('--n_channels', type=int, default=None,
                   help='Number of EMG channels. If omitted, read from each subject\'s stats.json.')
    p.add_argument('--src_rate', type=float, default=None,
                   help='Source sampling rate. If omitted, read from each subject\'s stats.json.')
    p.add_argument('--tgt_rate', type=float, default=1000.0)
    p.add_argument('--bp_low', type=float, default=20.0)
    p.add_argument('--bp_high', type=float, default=500.0)
    p.add_argument('--notch', type=float, nargs='*', default=[50.0, 60.0])
    p.add_argument('--notch_q', type=float, default=30.0)
    p.add_argument('--pool_a_ratio', type=float, default=0.9, help='[DEPRECATED, kept for back-compat] Fraction of subjects in Pool A')
    p.add_argument('--split_pcts', type=int, nargs='+', default=[85, 90],
                   help='Integer percentages of subjects to use as ID for each task. '
                        'Default: 85 (FFT track) and 90 (LP track). Outputs pool_<pct>/ per ratio.')
    p.add_argument('--subject_pattern', default='subject*')
    p.add_argument('--skip_per_subject', action='store_true',
                   help='Skip per-subject processing (use existing per_subject/ output for pool concat)')
    p.add_argument('--skip_pool_concat', action='store_true',
                   help='Only run per-subject processing; do not build pool concat')
    p.add_argument('--preprocessed', action='store_true',
                   help='Source data is already filtered+resampled+z-scored. Skip notch/bandpass/resample, only re-stack and pool-concat. Defensive z-score still applied (idempotent).')
    return p.parse_args()


def main():
    args = parse_args()
    src_root = args.src_root.rstrip('/')
    out_root = args.out_root.rstrip('/')

    subjects = discover_subjects(src_root, args.subject_pattern)
    if not subjects:
        raise SystemExit(f"No subject directories matching '{args.subject_pattern}' under {src_root}")
    print(f"Discovered {len(subjects)} subjects: {subjects}")

    # Build per-percentage splits (e.g. 85% -> ID/OOD; 90% -> ID/OOD)
    splits_info = {}
    for pct in args.split_pcts:
        ratio = pct / 100.0
        id_subs, ood_subs = split_pools(subjects, ratio)
        splits_info[str(pct)] = {'id': id_subs, 'ood': ood_subs}
        print(f"Split {pct}%: ID ({len(id_subs)})={id_subs}  |  OOD ({len(ood_subs)})={ood_subs}")

    if not args.skip_per_subject:
        print(f"\n=== Per-subject preprocessing ===")
        for sub in subjects:
            print(f"-- {sub}")
            sub_dir = os.path.join(src_root, sub)
            n_ch = args.n_channels
            if n_ch is None:
                meta = read_subject_meta(sub_dir)
                n_ch = meta.get('n_channels')
            if n_ch is None:
                n_ch = infer_n_channels_from_npy(sub_dir)
                if n_ch is not None:
                    print(f"   (inferred n_channels={n_ch} from train_emg.npy)")
            if n_ch is None:
                raise SystemExit(f"{sub}: cannot determine n_channels (no --n_channels, no stats.json, npy inspection failed)")
            process_subject(sub, src_root, out_root, n_ch, args.src_rate,
                            args.tgt_rate, args.bp_low, args.bp_high,
                            tuple(args.notch), args.notch_q,
                            preprocessed=args.preprocessed)
    else:
        print("\nSkipping per-subject processing (--skip_per_subject)")

    per_sub_root = os.path.join(out_root, 'per_subject')

    if not args.skip_pool_concat:
        for pct, sp in splits_info.items():
            print(f"\n=== Pool concat for split {pct}% ({len(sp['id'])} subjects) ===")
            # Output dir name: pool_85, pool_90, ...
            build_pool_concat(per_sub_root, sp['id'], pct, out_root)
    else:
        print("\nSkipping pool concat (--skip_pool_concat)")

    with open(os.path.join(out_root, 'pool_summary.json'), 'w') as f:
        json.dump({'all_subjects': subjects, 'splits': splits_info}, f, indent=2)

    print(f"\nDone.")
    print(f"  Per-subject (shareable): {per_sub_root}")
    for pct, sp in splits_info.items():
        print(f"  Pool {pct}% concat:           {os.path.join(out_root, f'pool_{pct}')}")
        print(f"    OOD subjects (per-subject, used as-is for cross-subject ZS): {sp['ood']}")


if __name__ == '__main__':
    main()
