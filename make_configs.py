"""Auto-generate config_<name>_lp.yaml + config_<name>_fft.yaml from a dataset's stats.json.

Reads `n_channels` and `n_classes` from the first subject's stats.json and fills
in a template config for both LP and FFT tracks.

Usage:
  python make_configs.py \\
      --src_root /data/hwu/tianhao_data/ROSHAMBO_processed \\
      --name     roshambo \\
      --data_out /data/hwu/workspace/Moirai2/data_processed/roshambo \\
      --res_root /data/hwu/workspace/Moirai2/results_moirai2/roshambo
"""
import argparse
import glob
import json
import os

import numpy as np
import yaml


# Candidate names for the EMG (X) and label (y) train arrays, in priority order.
# Falls back across naming conventions used by different *_processed datasets.
EMG_NAME_PATTERNS = ['train_emg.npy', 'X_train.npy', 'X_train_*.npy', 'train_PPGs_*.npy', 'train_*.npy']
LBL_NAME_PATTERNS = ['train_labels.npy', 'y_train.npy', 'y_train_*.npy', 'train_labels_*.npy']


def _first_match(sub_dir, patterns, exclude_label=False):
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(sub_dir, pat)))
        if exclude_label:
            hits = [h for h in hits if 'label' not in os.path.basename(h).lower()]
        if hits:
            return hits[0]
    return None


def _infer_n_channels(x):
    """x: ndarray of EMG. Object-dtype handled by inspecting first segment."""
    if x.dtype == object:
        first = x[0] if x.ndim >= 1 else x.item()
        first = np.asarray(first)
        if first.ndim == 1:
            return 1
        # (channels, time) or (time, channels) — assume channels is the smaller dim
        return int(min(first.shape))
    if x.ndim == 2:
        return 1
    if x.ndim == 3:
        # (N, C, T) — assume C is the smaller of the two trailing dims
        return int(min(x.shape[1], x.shape[2]))
    raise SystemExit(f"Cannot infer n_channels from array of shape {x.shape}")


def _infer_n_classes(y):
    if y.dtype == object:
        # Per-segment labels stored as object → flatten
        flat = np.concatenate([np.atleast_1d(np.asarray(v)).ravel() for v in y])
    else:
        flat = np.asarray(y).ravel()
    return int(len(np.unique(flat)))


def infer_from_npy(sub_dir):
    emg_path = _first_match(sub_dir, EMG_NAME_PATTERNS, exclude_label=True)
    lbl_path = _first_match(sub_dir, LBL_NAME_PATTERNS)
    if emg_path is None or lbl_path is None:
        raise SystemExit(
            f"Cannot find train EMG/label .npy in {sub_dir}. "
            f"Looked for {EMG_NAME_PATTERNS} and {LBL_NAME_PATTERNS}.")
    x = np.load(emg_path, allow_pickle=True)
    y = np.load(lbl_path, allow_pickle=True)
    n_ch  = _infer_n_channels(x)
    n_cls = _infer_n_classes(y)
    return n_ch, n_cls, emg_path, lbl_path


def auto_batch_size(n_channels):
    """Moirai2Wrapper flattens to B*C sequences through the encoder,
    so memory scales with batch_size * n_channels. Floor at 16."""
    if n_channels >= 16:  return 16   # CapgMyo (128ch), HD-EMG, etc.
    return 32


def common_template(n_channels, num_class, dataset_path, num_epochs):
    return {
        'downsample_ratio': 1,
        'normalization': 'none',     # prep already z-scored
        'normalize': 'none',         # consumed by load_data.get_data
        'methodology': 'pool_a_id',
        'resample': False,
        'resample_num': 1000,
        'dataset_path': dataset_path,
        'model_path': 'Salesforce/moirai-2.0-R-small',
        'task_name': 'classification',
        'n_channels': int(n_channels),
        'num_class': int(num_class),
        'weight': [1] * int(num_class),
        'freeze_embedder': False,
        'num_epochs': int(num_epochs),
        'weight_decay': 0.001,
        'batch_size': auto_batch_size(int(n_channels)),
        'scheduler_step_size': 20,
        'scheduler_gamma': 0.9,
        'save_model': True,          # need ckpts for Exp 2/3
        'early_stop_patience': 20,   # stop if val f1/mae doesn't improve for N epochs (0 = off)
        'early_stop_min_epochs': 30, # don't trigger early stop before this many epochs
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src_root', required=True, help='Dataset source root (e.g. .../ROSHAMBO_processed)')
    p.add_argument('--name',     required=True, help='Short dataset name used in filenames + output dirs')
    p.add_argument('--data_out', required=True, help='Where prep writes pool_a/ (used for dataset_path)')
    p.add_argument('--res_root', required=True, help='Where results go (used for output_dir)')
    p.add_argument('--num_epochs', type=int, default=100)
    p.add_argument('--lp_lr',  type=float, default=0.001)
    p.add_argument('--lp_dropout',  type=float, default=0.1)
    p.add_argument('--lp_split_pct',  type=int, default=90,
                   help='LP track ID split percentage (default 90, ⇒ uses pool_90/)')
    p.add_argument('--fft_lr', type=float, default=0.0001)
    p.add_argument('--fft_dropout', type=float, default=0.5)
    p.add_argument('--fft_split_pct', type=int, default=85,
                   help='FFT track ID split percentage (default 85, ⇒ uses pool_85/)')
    p.add_argument('--out_dir', default='.', help='Where to write the two yaml files')
    args = p.parse_args()

    # Try subject* first, then fall back to any dir containing train_emg.npy / X_train.npy
    sub_dirs = sorted(d for d in glob.glob(os.path.join(args.src_root, 'subject*')) if os.path.isdir(d))
    if not sub_dirs:
        sub_dirs = sorted(
            os.path.dirname(p)
            for p in glob.glob(os.path.join(args.src_root, '*', 'train_emg.npy'))
                   + glob.glob(os.path.join(args.src_root, '*', 'X_train.npy'))
        )
        sub_dirs = sorted(set(sub_dirs))
    if not sub_dirs:
        raise SystemExit(f"No subject-like dirs found in {args.src_root} (looked for subject*, */train_emg.npy, */X_train.npy)")

    n_channels = num_class = None
    source = None
    stats_path = os.path.join(sub_dirs[0], 'stats.json')
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            stats = json.load(f)
        n_channels = stats.get('n_channels')
        num_class  = stats.get('n_classes')
        if n_channels is not None and num_class is not None:
            source = f"stats.json ({stats_path})"

    if n_channels is None or num_class is None:
        # Fallback: infer directly from .npy files in the first subject
        n_channels, num_class, emg_p, lbl_p = infer_from_npy(sub_dirs[0])
        source = f"npy fallback (emg={emg_p}, lbl={lbl_p})"

    # LP and FFT each point at their own pool concat dir (different ID/OOD splits per spec)
    lp_dataset_path  = os.path.join(args.data_out, f'pool_{args.lp_split_pct}')  + '/'
    fft_dataset_path = os.path.join(args.data_out, f'pool_{args.fft_split_pct}') + '/'

    lp = common_template(n_channels, num_class, lp_dataset_path, args.num_epochs)
    lp['freeze_encoder'] = True
    lp['dropout'] = float(args.lp_dropout)
    lp['lr']      = float(args.lp_lr)
    lp['output_dir'] = os.path.join(args.res_root, 'id_lp') + '/'
    lp['split_pct'] = int(args.lp_split_pct)

    fft = common_template(n_channels, num_class, fft_dataset_path, args.num_epochs)
    fft['freeze_encoder'] = False
    fft['dropout'] = float(args.fft_dropout)
    fft['lr']      = float(args.fft_lr)
    fft['output_dir'] = os.path.join(args.res_root, 'id_fft') + '/'
    fft['split_pct'] = int(args.fft_split_pct)
    fft['batch_size'] = 8

    os.makedirs(args.out_dir, exist_ok=True)
    lp_path  = os.path.join(args.out_dir, f'config_{args.name}_lp.yaml')
    fft_path = os.path.join(args.out_dir, f'config_{args.name}_fft.yaml')
    with open(lp_path, 'w') as f:
        yaml.dump(lp, f, default_flow_style=False, sort_keys=False)
    with open(fft_path, 'w') as f:
        yaml.dump(fft, f, default_flow_style=False, sort_keys=False)

    print(f"Wrote {lp_path}")
    print(f"Wrote {fft_path}")
    print(f"  n_channels={n_channels}  num_class={num_class}")
    print(f"  LP  dataset_path={lp_dataset_path}  (split {args.lp_split_pct}%)")
    print(f"  FFT dataset_path={fft_dataset_path} (split {args.fft_split_pct}%)")
    print(f"  inferred from: {source}")


if __name__ == '__main__':
    main()
