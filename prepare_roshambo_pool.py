"""ROSHAMBO preprocessing + Pool A concatenation for the In-Distribution (Exp 1) baseline.

Pipeline per 3-second EMG segment (per spec):
  1. Notch filter (50 Hz and 60 Hz, removes powerline interference)
  2. Bandpass filter (20-500 Hz, clamped to source Nyquist - 1)
  3. Resample to 1000 Hz
  4. Per-segment, per-channel Z-score (instance normalization)

Outputs:
  /data/hwu/workspace/Moirai2/data_processed/roshambo/per_subject/subjectXX/
      train_emg.npy, train_labels.npy, val_emg.npy, val_labels.npy,
      test_emg.npy, test_labels.npy, stats.json
      (shareable per-subject processed dataset)

  /data/hwu/workspace/Moirai2/data_processed/roshambo/pool_a/
      X_train.npy, y_train.npy, X_val.npy, y_val.npy, X_test.npy, y_test.npy
      (Pool A concatenated, consumed by moirai2_trainer.py "Standard" file detection)

Pool B (subject10 here) stays per-subject — used directly for OOD eval (Exp 2/3).
"""
import os
import json
import numpy as np
from scipy import signal

SRC_ROOT = '/data/hwu/tianhao_data/ROSHAMBO_processed'
OUT_ROOT = '/data/hwu/workspace/Moirai2/data_processed/roshambo'

# 90/10 population split per spec. 10 subjects -> 9 / 1.
ALL_SUBJECTS = [f'subject{i:02d}' for i in range(1, 11)]
POOL_A = ALL_SUBJECTS[:9]   # subject01 .. subject09
POOL_B = ALL_SUBJECTS[9:]   # subject10

N_CHANNELS = 8
TARGET_RATE = 1000          # Hz
BP_LOW = 20.0               # Hz
BP_HIGH = 500.0             # Hz (will be clamped to source Nyquist - 1 if needed)
NOTCH_FREQS = (50.0, 60.0)  # Hz, both applied to be region-agnostic
NOTCH_Q = 30.0              # Quality factor


# ─────────── filtering helpers (operate along last axis) ───────────

def _apply_notch(x, freq, fs, q=NOTCH_Q):
    """Apply IIR notch filter along the last axis."""
    b, a = signal.iirnotch(w0=freq, Q=q, fs=fs)
    return signal.filtfilt(b, a, x, axis=-1)


def _apply_bandpass(x, low, high, fs, order=4):
    """Apply zero-phase Butterworth bandpass along the last axis."""
    sos = signal.butter(order, [low, high], btype='band', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, x, axis=-1)


def _resample_to(x, src_rate, tgt_rate):
    """Polyphase resample along the last axis."""
    if src_rate == tgt_rate:
        return x
    from math import gcd
    g = gcd(int(src_rate), int(tgt_rate))
    up, down = int(tgt_rate // g), int(src_rate // g)
    return signal.resample_poly(x, up, down, axis=-1)


# ─────────── load + canonicalize shape ───────────

def _load_segments(path):
    """Return a list of per-segment arrays, each (C, W) float64 with C == N_CHANNELS."""
    a = np.load(path, allow_pickle=True)

    # Object array (or 1D-of-arrays): each element is one segment
    if a.dtype == object or (a.ndim == 1 and isinstance(a[0], np.ndarray)):
        raw_segs = [np.asarray(s) for s in a]
    elif a.ndim == 3:
        # Already stacked (N, C, W) or (N, W, C)
        if a.shape[1] == N_CHANNELS:
            raw_segs = [a[i] for i in range(a.shape[0])]
        elif a.shape[2] == N_CHANNELS:
            raw_segs = [a[i].T for i in range(a.shape[0])]
        else:
            raise ValueError(f"{path}: 3D shape {a.shape} has no axis matching n_channels={N_CHANNELS}")
    else:
        raise ValueError(f"{path}: unsupported shape {a.shape}, dtype {a.dtype}")

    out = []
    for s in raw_segs:
        if s.ndim != 2:
            raise ValueError(f"{path}: per-segment ndim={s.ndim}, expected 2 (C, W)")
        if s.shape[0] == N_CHANNELS:
            pass
        elif s.shape[1] == N_CHANNELS:
            s = s.T
        else:
            raise ValueError(f"{path}: per-segment shape {s.shape} has no axis matching n_channels={N_CHANNELS}")
        out.append(s.astype(np.float64))
    return out


def _load_labels(path):
    """Return 1D int64 array of labels. Handles object-array storage."""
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


# ─────────── per-subject processing ───────────

def process_subject(sub):
    src_dir = os.path.join(SRC_ROOT, sub)
    out_dir = os.path.join(OUT_ROOT, 'per_subject', sub)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(src_dir, 'stats.json')) as f:
        stats = json.load(f)
    src_rate = float(stats['sampling_rate'])

    # Clamp bandpass upper edge to source Nyquist - 1 (filter design requirement)
    bp_high = min(BP_HIGH, src_rate / 2.0 - 1.0)
    if bp_high <= BP_LOW:
        raise ValueError(f"{sub}: source rate {src_rate} Hz too low for bandpass [{BP_LOW}, {BP_HIGH}]")

    summary = {
        'subject': sub,
        'src_sampling_rate': src_rate,
        'tgt_sampling_rate': TARGET_RATE,
        'bandpass_hz': [BP_LOW, bp_high],
        'notch_hz': list(NOTCH_FREQS),
        'normalization': 'per-segment per-channel z-score',
        'n_channels': N_CHANNELS,
        'n_classes': stats.get('n_classes'),
        'label_map': stats.get('label_map'),
        'splits': {},
    }

    for split in ('train', 'val', 'test'):
        segs = _load_segments(os.path.join(src_dir, f'{split}_emg.npy'))   # list of (C, W_src)
        y = _load_labels(os.path.join(src_dir, f'{split}_labels.npy'))
        if len(segs) != len(y):
            raise ValueError(f"{sub}/{split}: emg N={len(segs)} vs labels N={len(y)}")

        processed = []
        for s in segs:
            # 1) Notch (each frequency only if below source Nyquist)
            for f0 in NOTCH_FREQS:
                if f0 < src_rate / 2.0:
                    s = _apply_notch(s, f0, src_rate)
            # 2) Bandpass
            s = _apply_bandpass(s, BP_LOW, bp_high, src_rate)
            # 3) Resample to target rate
            s = _resample_to(s, src_rate, TARGET_RATE)
            # 4) Per-channel z-score (this segment only)
            mean = s.mean(axis=-1, keepdims=True)
            std = s.std(axis=-1, keepdims=True)
            s = (s - mean) / (std + 1e-8)
            processed.append(s.astype(np.float32))

        widths = [p.shape[1] for p in processed]
        if len(set(widths)) == 1:
            x = np.stack(processed, axis=0)
        else:
            W_max = max(widths)
            print(f"  [{sub}/{split}] variable post-resample widths {min(widths)}..{W_max} — right-padding with zeros")
            x = np.zeros((len(processed), N_CHANNELS, W_max), dtype=np.float32)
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


# ─────────── Pool A concat (consumed by trainer) ───────────

def _pad_right_to(x, w_target):
    """Right-pad (N, C, W) to (N, C, w_target) with zeros."""
    n, c, w = x.shape
    if w == w_target:
        return x
    out = np.zeros((n, c, w_target), dtype=x.dtype)
    out[:, :, :w] = x
    return out


def build_pool_a_concat():
    out_dir = os.path.join(OUT_ROOT, 'pool_a')
    os.makedirs(out_dir, exist_ok=True)
    summary = {'pool': 'a', 'subjects': POOL_A, 'splits': {}}

    for split in ('train', 'val', 'test'):
        xs, ys = [], []
        for sub in POOL_A:
            sd = os.path.join(OUT_ROOT, 'per_subject', sub)
            xs.append(np.load(os.path.join(sd, f'{split}_emg.npy')))
            ys.append(np.load(os.path.join(sd, f'{split}_labels.npy')))
        w_max = max(x.shape[2] for x in xs)
        xs = [_pad_right_to(x, w_max) for x in xs]
        X = np.concatenate(xs, axis=0)
        Y = np.concatenate(ys, axis=0)
        np.save(os.path.join(out_dir, f'X_{split}.npy'), X)
        np.save(os.path.join(out_dir, f'y_{split}.npy'), Y)
        per_class = {int(c): int((Y == c).sum()) for c in np.unique(Y)}
        summary['splits'][split] = {'shape': list(X.shape), 'class_counts': per_class}
        print(f"  [pool_a/{split}] X={X.shape}  y={Y.shape}  per-class={per_class}  (padded to W={w_max})")

    with open(os.path.join(out_dir, 'pool_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote pool_a -> {out_dir}")


if __name__ == '__main__':
    print(f"=== Per-subject preprocessing ({len(ALL_SUBJECTS)} subjects) ===")
    for sub in ALL_SUBJECTS:
        print(f"-- {sub}")
        process_subject(sub)

    print(f"\n=== Pool A concatenation ({len(POOL_A)} subjects) ===")
    build_pool_a_concat()

    print(f"\nPool A: {POOL_A}")
    print(f"Pool B: {POOL_B}  (used per-subject for OOD; no concat needed)")
    print(f"Per-subject processed (shareable): {os.path.join(OUT_ROOT, 'per_subject')}")
    print(f"Pool A concat (for ID trainer):    {os.path.join(OUT_ROOT, 'pool_a')}")
