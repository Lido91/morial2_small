"""Exp 3: Few-Shot OOD Adaptation.

For each Pool B subject × each ratio in {0.05, 0.10}, load the ID base
checkpoint (LP or FFT track), fine-tune on a stratified subset of that
subject's train_emg, then evaluate on that subject's test_emg.

Examples:
  # Few-shot LP (uses id_lp ckpt, freeze_encoder=True from config)
  python run_fewshot_ood.py \\
      --config_path config_roshambo_lp.yaml \\
      --base_ckpt   results_moirai2/roshambo/id_lp/<TS>/Moirai2_model.pth \\
      --pool_root   /data/hwu/workspace/Moirai2/data_processed/roshambo \\
      --ratios 0.05 0.10 \\
      --output_dir  results_moirai2/roshambo/fs_lp

  # Few-shot FFT (uses id_fft ckpt, freeze_encoder=False from config)
  python run_fewshot_ood.py \\
      --config_path config_roshambo_fft.yaml \\
      --base_ckpt   results_moirai2/roshambo/id_fft/<TS>/Moirai2_model.pth \\
      --pool_root   /data/hwu/workspace/Moirai2/data_processed/roshambo \\
      --ratios 0.05 0.10 \\
      --output_dir  results_moirai2/roshambo/fs_fft
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from args import read_yaml
from run_zeroshot_ood import build_model, evaluate, macro_metrics, metrics_with_ci, print_block


def stratified_sample(labels, ratio, min_per_class, rng):
    """Return sorted indices: round(ratio * N_c) per class, floored at min_per_class."""
    classes = np.unique(labels)
    sel = []
    for c in classes:
        idx = np.where(labels == c)[0]
        k = max(min_per_class, int(round(len(idx) * ratio)))
        k = min(k, len(idx))
        sel.extend(rng.choice(idx, k, replace=False).tolist())
    return np.array(sorted(sel))


def stratified_sample_n(labels, n_total, rng):
    """Pick n_total samples stratified across classes.
    base = n_total // n_classes per class; remaining 'extra' samples go to random classes."""
    classes = np.unique(labels)
    n_classes = len(classes)
    if n_classes == 0 or n_total <= 0:
        return np.array([], dtype=np.int64)

    if n_total < n_classes:
        # Not enough budget for each class — pick n_total random classes, 1 sample each
        chosen_idx = rng.choice(len(classes), size=n_total, replace=False)
        chosen_classes = classes[chosen_idx]
        sel = []
        for c in chosen_classes:
            idx = np.where(labels == c)[0]
            sel.extend(rng.choice(idx, 1, replace=False).tolist())
        return np.array(sorted(sel))

    base = n_total // n_classes
    extra = n_total - base * n_classes
    extra_idx = set(rng.choice(len(classes), size=extra, replace=False).tolist()) if extra > 0 else set()
    sel = []
    for j, c in enumerate(classes):
        idx = np.where(labels == c)[0]
        k = base + (1 if j in extra_idx else 0)
        k = min(k, len(idx))
        if k > 0:
            sel.extend(rng.choice(idx, k, replace=False).tolist())
    return np.array(sorted(sel))


def stratified_sample_per_class(labels, k_per_class, rng):
    """K-shot: pick exactly k_per_class samples from each class (capped at class size).
    This is the standard EMG few-shot convention (e.g. '5-shot' = 5 per gesture)."""
    classes = np.unique(labels)
    sel = []
    for c in classes:
        idx = np.where(labels == c)[0]
        k = min(k_per_class, len(idx))
        if k > 0:
            sel.extend(rng.choice(idx, k, replace=False).tolist())
    return np.array(sorted(sel))


def make_loader(x, y, batch_size, task, shuffle):
    if x.ndim == 2:
        x = x.reshape(x.shape[0], 1, x.shape[1])
    x_t = torch.tensor(x, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long if task == 'classification' else torch.float32)
    return DataLoader(TensorDataset(x_t, y_t), batch_size=batch_size, shuffle=shuffle)


def fine_tune(model, train_loader, val_loader, criterion, optimizer, n_epochs, device):
    """Train for n_epochs. Restore best-val-Macro-F1 weights at the end. Returns best val F1."""
    best_f1 = -1.0
    best_state = None
    for epoch in range(n_epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            out = model(x_enc=x)
            loss = criterion(out.logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        preds, labels = evaluate(model, val_loader, device)
        m = macro_metrics(preds, labels)
        if m['f1'] > best_f1:
            best_f1 = m['f1']
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_f1


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config_path', required=True)
    parser.add_argument('--base_ckpt',   required=True, help='ID-trained checkpoint to adapt from')
    parser.add_argument('--pool_root',   required=True)
    parser.add_argument('--split_pct',   type=int, default=None,
                        help='Which split to draw OOD subjects from (e.g. 85 for FFT track, 90 for LP track). '
                             'If omitted, read from config["split_pct"], else default to 85.')
    parser.add_argument('--pool_b_subjects', nargs='*', default=None,
                        help='Override Pool B list. Default: read from pool_summary.json[splits][split_pct][ood]')
    parser.add_argument('--ratios', type=float, nargs='*', default=None,
                        help='Ratio-based sampling: pick round(ratio*N_c) samples per class. '
                             'Mutually exclusive with --n_shots / --shots_per_class.')
    parser.add_argument('--n_shots', type=int, nargs='*', default=None,
                        help='Fixed-count TOTAL samples per subject, stratified across classes.')
    parser.add_argument('--shots_per_class', type=int, nargs='*', default=None,
                        help='K-shot per class: pick exactly K samples from each class per subject. '
                             'EMG/few-shot convention. Per spec #4: --shots_per_class 5.')
    parser.add_argument('--fewshot_epochs', type=int, default=50)
    parser.add_argument('--fewshot_lr', type=float, default=None,
                        help='Override LR for few-shot. Default: use config[lr]')
    parser.add_argument('--min_per_class', type=int, default=1)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--n_bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dry_run', action='store_true',
                        help='Smoke test: 1st OOD subject, 1 epoch, 2 batches, n_bootstrap=10.')
    args = parser.parse_args()

    if args.dry_run:
        args.fewshot_epochs = 1
        args.n_bootstrap = 10
        if args.shots_per_class is None and args.n_shots is None and args.ratios is None:
            args.shots_per_class = [5]
        print(f"[DRY RUN] fewshot_epochs=1, n_bootstrap=10, only 1st OOD subject")

    rng = np.random.RandomState(args.seed)
    torch.manual_seed(args.seed)

    # Resolve sampling mode. Priority: shots_per_class > n_shots > ratios > default.
    modes_set = sum(x is not None for x in (args.shots_per_class, args.n_shots, args.ratios))
    if modes_set > 1:
        raise SystemExit("Use only one of --shots_per_class / --n_shots / --ratios.")
    if args.shots_per_class is not None:
        specs = [{'kind': 'per_class', 'k': int(k), 'key': f'k{int(k)}'} for k in args.shots_per_class]
    elif args.n_shots is not None:
        specs = [{'kind': 'count', 'n': int(n), 'key': f'n{int(n)}'} for n in args.n_shots]
    else:
        ratios = args.ratios if args.ratios is not None else [0.05, 0.10]
        specs = [{'kind': 'ratio', 'ratio': float(r), 'key': f'{float(r):.2f}'} for r in ratios]

    config = read_yaml(args.config_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    split_pct = args.split_pct or config.get('split_pct') or 85
    pool_dir_name = f'pool_{split_pct}'
    if args.pool_b_subjects is None:
        with open(os.path.join(args.pool_root, 'pool_summary.json')) as f:
            summary = json.load(f)
        if 'splits' in summary and str(split_pct) in summary['splits']:
            args.pool_b_subjects = summary['splits'][str(split_pct)]['ood']
        else:
            args.pool_b_subjects = summary.get('pool_b', [])
    if not args.pool_b_subjects:
        raise SystemExit(f'No OOD subjects found for split {split_pct}% in pool_summary.json')
    print(f"Using ID/OOD split = {split_pct}% (pool dir: {pool_dir_name})")

    # Rebuild label_map from Pool ID concat for this split.
    label_map = None
    if config['task_name'] == 'classification':
        pa = os.path.join(args.pool_root, pool_dir_name)
        all_labels = np.concatenate([
            np.load(os.path.join(pa, 'y_train.npy')),
            np.load(os.path.join(pa, 'y_val.npy')),
            np.load(os.path.join(pa, 'y_test.npy')),
        ])
        unique_labels = np.unique(all_labels)
        label_map = {int(v): i for i, v in enumerate(unique_labels)}
        true_num_class = len(unique_labels)
        if config.get('num_class') != true_num_class:
            print(f"Overriding config num_class {config.get('num_class')} -> {true_num_class} (from Pool {split_pct}%)")
            config['num_class'] = true_num_class
        print(f"Pool {split_pct}% label_map: {label_map}")

    def _remap(y):
        if label_map is None: return y
        return np.array([label_map[int(v)] for v in y], dtype=np.int64)

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Pool B: {args.pool_b_subjects}")
    print(f"Specs: {[s['key'] for s in specs]}  |  Few-shot epochs: {args.fewshot_epochs}")
    print(f"Base ckpt: {args.base_ckpt}")
    print(f"Freeze encoder (from config): {config.get('freeze_encoder', False)}")

    per_root = os.path.join(args.pool_root, 'per_subject')
    results = {
        'config_path': args.config_path,
        'base_ckpt': args.base_ckpt,
        'specs': specs,
        'fewshot_epochs': args.fewshot_epochs,
        'min_per_class': args.min_per_class,
        'setting': ('LP' if config.get('freeze_encoder', False) else 'FFT'),
        'num_class': config.get('num_class'),
        'label_map': label_map,
        'subjects': {},
    }

    for sub in args.pool_b_subjects:
        sd = os.path.join(per_root, sub)
        x_train = np.load(os.path.join(sd, 'train_emg.npy'))
        y_train = _remap(np.load(os.path.join(sd, 'train_labels.npy')))
        x_val   = np.load(os.path.join(sd, 'val_emg.npy'))
        y_val   = _remap(np.load(os.path.join(sd, 'val_labels.npy')))
        x_test  = np.load(os.path.join(sd, 'test_emg.npy'))
        y_test  = _remap(np.load(os.path.join(sd, 'test_labels.npy')))

        per_class_train_full = {int(c): int((y_train == c).sum()) for c in np.unique(y_train)}
        per_class_val        = {int(c): int((y_val   == c).sum()) for c in np.unique(y_val)}
        per_class_test       = {int(c): int((y_test  == c).sum()) for c in np.unique(y_test)}
        print(f"\n=== Few-shot subject = {sub} ===")
        print(f"  train_full  N={len(y_train)}  per_class={per_class_train_full}")
        print(f"  val         N={len(y_val)}    per_class={per_class_val}")
        print(f"  test        N={len(y_test)}   per_class={per_class_test}")

        results['subjects'][sub] = {
            'n_train_total': int(len(y_train)),
            'n_val': int(len(y_val)),
            'n_test': int(len(y_test)),
            'per_class_train_full': per_class_train_full,
            'per_class_val': per_class_val,
            'per_class_test': per_class_test,
            'shots': {},
        }

        for spec in specs:
            if spec['kind'] == 'per_class':
                print(f"\n=== {sub} | shots_per_class={spec['k']} ===")
                sel = stratified_sample_per_class(y_train, spec['k'], rng)
            elif spec['kind'] == 'count':
                print(f"\n=== {sub} | n_shots={spec['n']} ===")
                sel = stratified_sample_n(y_train, spec['n'], rng)
            else:
                print(f"\n=== {sub} | ratio={spec['ratio']:.0%} ===")
                sel = stratified_sample(y_train, spec['ratio'], args.min_per_class, rng)
            x_sub, y_sub = x_train[sel], y_train[sel]
            per_class = {int(c): int((y_sub == c).sum()) for c in np.unique(y_sub)}
            print(f"  Sampled {len(sel)} / {len(y_train)} train samples  per-class={per_class}")

            # Fresh model each (ratio, subject) — start from the same ID base
            model = build_model(config, args.base_ckpt, device)

            bs_train = max(1, min(config.get('batch_size', 32), len(x_sub)))
            bs_eval  = max(1, config.get('batch_size', 32))
            train_loader = make_loader(x_sub,  y_sub,  bs_train, config['task_name'], shuffle=True)
            val_loader   = make_loader(x_val,  y_val,  bs_eval,  config['task_name'], shuffle=False)
            test_loader  = make_loader(x_test, y_test, bs_eval,  config['task_name'], shuffle=False)

            lr = args.fewshot_lr if args.fewshot_lr is not None else config['lr']
            optimizer = torch.optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=lr,
                weight_decay=config.get('weight_decay', 0.0),
            )
            criterion = nn.CrossEntropyLoss()

            best_val_f1 = fine_tune(model, train_loader, val_loader, criterion, optimizer,
                                    args.fewshot_epochs, device)
            print(f"  Best val Macro-F1 during fine-tune: {best_val_f1:.4f}")

            preds, labels = evaluate(model, test_loader, device)
            ci = metrics_with_ci(preds, labels, n_bootstrap=args.n_bootstrap)
            results['subjects'][sub]['shots'][spec['key']] = {
                'spec': spec,
                'n_train_used': int(len(sel)),
                'per_class_train': per_class,
                'best_val_f1': float(best_val_f1),
                'metrics': ci,
            }
            print_block(f"{sub} | {spec['key']} | TEST", ci)

    out_file = os.path.join(args.output_dir, 'fewshot_results.json')
    with open(out_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_file}")


if __name__ == '__main__':
    main()
