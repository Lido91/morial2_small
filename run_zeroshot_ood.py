"""Exp 2: Zero-Shot OOD Generalization.

Load an ID-trained checkpoint (LP or FFT), run inference on each Pool B subject's
test set without any further training. Report per-subject and aggregate Macro-F1
and Accuracy with bootstrap 95% CI.

Pool B is read from <pool_root>/pool_summary.json (written by prepare_dataset.py),
or overridden via --pool_b_subjects.

Examples:
  # Zero-shot LP
  python run_zeroshot_ood.py \\
      --config_path config_roshambo_lp.yaml \\
      --ckpt_path results_moirai2/roshambo/id_lp/<TIMESTAMP>/Moirai2_model.pth \\
      --pool_root /data/hwu/workspace/Moirai2/data_processed/roshambo \\
      --output_dir results_moirai2/roshambo/zs_lp

  # Zero-shot FFT
  python run_zeroshot_ood.py \\
      --config_path config_roshambo_fft.yaml \\
      --ckpt_path results_moirai2/roshambo/id_fft/<TIMESTAMP>/Moirai2_model.pth \\
      --pool_root /data/hwu/workspace/Moirai2/data_processed/roshambo \\
      --output_dir results_moirai2/roshambo/zs_fft
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from args import read_yaml
from load_data import get_data
from moirai2_trainer import Moirai2Wrapper


def build_model(config, ckpt_path, device):
    from uni2ts.model.moirai2 import Moirai2Module
    backbone = Moirai2Module.from_pretrained(config['model_path'])
    model = Moirai2Wrapper(
        backbone=backbone,
        n_channels=config['n_channels'],
        num_class=config['num_class'],
        task_name=config['task_name'],
        freeze_encoder=config.get('freeze_encoder', False),
        dropout=config.get('dropout', 0.0),
    ).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def evaluate(model, loader, device, max_batches=0):
    preds, labels = [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if max_batches > 0 and i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            out = model(x_enc=x)
            _, p = torch.max(out.logits, dim=1)
            preds.extend(p.cpu().numpy())
            labels.extend(y.cpu().numpy())
    return np.array(preds), np.array(labels)


def macro_metrics(preds, labels):
    acc = float(accuracy_score(labels, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average='macro', zero_division=0)
    return {'accuracy': acc, 'precision': float(prec), 'recall': float(rec), 'f1': float(f1)}


def metrics_with_ci(preds, labels, n_bootstrap=1000, alpha=0.05):
    point = macro_metrics(preds, labels)
    n = len(labels)
    boot = np.zeros((n_bootstrap, 4), dtype=np.float64)
    for i in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        m = macro_metrics(preds[idx], labels[idx])
        boot[i] = [m['accuracy'], m['precision'], m['recall'], m['f1']]
    out = {}
    for j, name in enumerate(['accuracy', 'precision', 'recall', 'f1']):
        vals = boot[:, j]
        out[name] = {
            'point': point[name],
            'boot_mean': float(np.mean(vals)),
            'se': float(np.std(vals)),
            'ci_low': float(np.percentile(vals, 100 * alpha / 2)),
            'ci_high': float(np.percentile(vals, 100 * (1 - alpha / 2))),
        }
    return out


def print_block(title, ci):
    print(f"\n[{title}]")
    for m, v in ci.items():
        print(f"  {m:9s} = {v['point']:.4f}  "
              f"(boot_mean={v['boot_mean']:.4f}  SE={v['se']:.4f}  "
              f"95% CI=[{v['ci_low']:.4f}, {v['ci_high']:.4f}])")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config_path', required=True, help='Same config used for ID training (architecture must match ckpt)')
    parser.add_argument('--ckpt_path',   required=True, help='Path to ID-trained Moirai2_model.pth')
    parser.add_argument('--pool_root',   required=True, help='Prep output root (contains per_subject/ and pool_summary.json)')
    parser.add_argument('--split_pct',   type=int, default=None,
                        help='Which ID/OOD split to use as Pool B (e.g. 85 → uses splits["85"]["ood"]). '
                             'If omitted, read from config["split_pct"], else default to 85.')
    parser.add_argument('--pool_b_subjects', nargs='*', default=None,
                        help='Override Pool B list. Default: read from pool_summary.json[splits][split_pct][ood]')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--n_bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dry_run', action='store_true',
                        help='Smoke test: only first OOD subject, 2 batches max, n_bootstrap=10.')
    parser.add_argument('--max_batches', type=int, default=0,
                        help='Cap batches per subject (0 = no cap). Forced to 2 by --dry_run.')
    args = parser.parse_args()

    if args.dry_run:
        args.n_bootstrap = 10
        args.max_batches = max(args.max_batches, 2)
        print(f"[DRY RUN] only first OOD subject, max_batches={args.max_batches}, n_bootstrap=10")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = read_yaml(args.config_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Resolve which split's OOD subjects to use
    split_pct = args.split_pct or config.get('split_pct') or 85
    pool_dir_name = f'pool_{split_pct}'
    if args.pool_b_subjects is None:
        with open(os.path.join(args.pool_root, 'pool_summary.json')) as f:
            summary = json.load(f)
        # New format: splits[str(pct)][ood/id]; fallback to old pool_b for back-compat
        if 'splits' in summary and str(split_pct) in summary['splits']:
            args.pool_b_subjects = summary['splits'][str(split_pct)]['ood']
        else:
            args.pool_b_subjects = summary.get('pool_b', [])
    if not args.pool_b_subjects:
        raise SystemExit(f'No OOD subjects found for split {split_pct}% in pool_summary.json')
    if args.dry_run:
        args.pool_b_subjects = args.pool_b_subjects[:1]
    print(f"Using ID/OOD split = {split_pct}% (pool dir: {pool_dir_name})")

    # Rebuild label_map from Pool ID (the concatenated train+val+test for this split).
    # Override config['num_class'] with the Pool ID truth so head shape matches the ckpt.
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
            print(f"Overriding config num_class {config.get('num_class')} -> {true_num_class} (from Pool A)")
            config['num_class'] = true_num_class
        print(f"Pool A label_map: {label_map}")

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Pool B: {args.pool_b_subjects}")
    print(f"Loading checkpoint: {args.ckpt_path}")
    model = build_model(config, args.ckpt_path, device)

    per_root = os.path.join(args.pool_root, 'per_subject')
    results = {
        'config_path': args.config_path,
        'ckpt_path': args.ckpt_path,
        'pool_b_subjects': args.pool_b_subjects,
        'n_bootstrap': args.n_bootstrap,
        'setting': ('LP' if config.get('freeze_encoder', False) else 'FFT'),
        'num_class': config.get('num_class'),
        'label_map': label_map,
        'subjects': {},
    }
    all_preds, all_labels = [], []

    print('\n=== Zero-shot eval — sample partition (Pool B test only, no training) ===')
    for sub in args.pool_b_subjects:
        sub_dir = os.path.join(per_root, sub)
        loader = get_data(
            os.path.join(sub_dir, 'test_emg.npy'),
            os.path.join(sub_dir, 'test_labels.npy'),
            batch_size=config.get('batch_size', 32),
            task=config['task_name'],
            resample=config.get('resample', False),
            resample_num=config.get('resample_num', 1000),
            shuffle=False,
            normalize=config.get('normalize', 'minmax'),
            label_map=label_map,
        )
        preds, labels = evaluate(model, loader, device, max_batches=args.max_batches)
        per_class = {int(c): int((labels == c).sum()) for c in np.unique(labels)}
        print(f"  {sub:20s}  N_test={len(labels)}  per_class={per_class}")
        ci = metrics_with_ci(preds, labels, n_bootstrap=args.n_bootstrap)
        results['subjects'][sub] = {
            'n_test': int(len(labels)),
            'per_class_test': per_class,
            'metrics': ci,
        }
        all_preds.append(preds)
        all_labels.append(labels)
        print_block(sub, ci)

    if len(args.pool_b_subjects) > 1:
        agg_p = np.concatenate(all_preds)
        agg_l = np.concatenate(all_labels)
        agg_ci = metrics_with_ci(agg_p, agg_l, n_bootstrap=args.n_bootstrap)
        results['aggregate'] = {'n_test': int(len(agg_l)), 'metrics': agg_ci}
        print_block('AGGREGATE Pool B', agg_ci)

    out_file = os.path.join(args.output_dir, 'zeroshot_results.json')
    with open(out_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_file}")


if __name__ == '__main__':
    main()
