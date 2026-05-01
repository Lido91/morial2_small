import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import types
import json
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from args import *
from load_data import get_data
import shutil
import argparse
from datetime import datetime
import os
import logging
import torch.optim.lr_scheduler as lr_scheduler
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
torch.cuda.empty_cache()


class Moirai2Wrapper(nn.Module):
    """Wraps Moirai2 backbone with a classification/regression head."""

    def __init__(self, backbone, n_channels, num_class, task_name,
                 freeze_encoder=False, dropout=0.5):
        super().__init__()
        self.backbone = backbone
        self.n_channels = n_channels
        self.task_name = task_name
        self.patch_size = backbone.patch_size   # 16 for small
        self.d_model = backbone.d_model         # 384 for small

        if freeze_encoder:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.dropout_layer = nn.Dropout(dropout)

        out_dim = num_class if task_name == 'classification' else 1
        self.head = nn.Linear(self.d_model, out_dim)

    def forward(self, x_enc):
        # x_enc: [batch_size, n_channels, seq_len]
        from uni2ts.common.torch_util import packed_causal_attention_mask

        batch_size, n_channels, seq_len = x_enc.shape

        # Pad front to make seq_len a multiple of patch_size
        pad_len = (self.patch_size - seq_len % self.patch_size) % self.patch_size
        if pad_len > 0:
            x_enc = F.pad(x_enc, (pad_len, 0), value=0)
        padded_len = x_enc.shape[-1]
        num_patches = padded_len // self.patch_size

        # Flatten channels: [batch_size * n_channels, num_patches, patch_size]
        x_flat = x_enc.reshape(batch_size * n_channels, padded_len)
        x_patched = x_flat.reshape(batch_size * n_channels, num_patches, self.patch_size)

        # observed_mask: True = valid data, False = padded
        observed = torch.ones(batch_size * n_channels, padded_len,
                              dtype=torch.bool, device=x_enc.device)
        if pad_len > 0:
            observed[:, :pad_len] = False
        observed_mask = observed.reshape(batch_size * n_channels, num_patches, self.patch_size)

        # Auxiliary tensors
        sample_id = torch.zeros(batch_size * n_channels, num_patches,
                                dtype=torch.long, device=x_enc.device)
        time_id = torch.arange(num_patches, device=x_enc.device).unsqueeze(0).expand(
            batch_size * n_channels, -1)
        variate_id = torch.zeros(batch_size * n_channels, num_patches,
                                 dtype=torch.long, device=x_enc.device)
        prediction_mask = torch.zeros(batch_size * n_channels, num_patches,
                                      dtype=torch.bool, device=x_enc.device)

        # Extract embeddings by replicating the backbone's forward internals
        m = self.backbone
        loc, scale = m.scaler(
            x_patched,
            observed_mask * ~prediction_mask.unsqueeze(-1),
            sample_id,
            variate_id,
        )
        scaled_target = (x_patched - loc) / scale
        input_tokens = torch.cat([scaled_target, observed_mask.float()], dim=-1)
        reprs = m.in_proj(input_tokens)
        reprs = m.encoder(
            reprs,
            packed_causal_attention_mask(sample_id, time_id),
            time_id=time_id,
            var_id=variate_id,
        )
        # reprs: [batch_size * n_channels, num_patches, d_model]

        # Mean-pool across patches → [batch_size * n_channels, d_model]
        embeddings = reprs.mean(dim=1)

        # Mean-pool across channels → [batch_size, d_model]
        embeddings = embeddings.reshape(batch_size, n_channels, self.d_model)
        embeddings = embeddings.mean(dim=1)

        embeddings = self.dropout_layer(embeddings)
        logits = self.head(embeddings)

        return types.SimpleNamespace(logits=logits)


class CustomTrainer:
    def __init__(self, config):

        # Methodology
        self.methodology = config['methodology']

        # Dataset
        self.dataset_path = config['dataset_path']
        self.resample = config['resample']
        self.resample_num = config['resample_num']

        # Auto-detect file naming
        import glob
        if os.path.exists(self.dataset_path + 'X_train.npy'):
            suffix = ''
            print(f'Using file suffix: "{suffix}"')
            self.train_data = self.dataset_path + f'X_train{suffix}.npy'
            self.train_label = self.dataset_path + f'y_train{suffix}.npy'
            self.val_data = self.dataset_path + f'X_val{suffix}.npy'
            self.val_label = self.dataset_path + f'y_val{suffix}.npy'
            self.test_data = self.dataset_path + f'X_test{suffix}.npy'
            self.test_label = self.dataset_path + f'y_test{suffix}.npy'
        elif os.path.exists(self.dataset_path + 'train_emg.npy'):
            # ROSHAMBO per-subject naming: train_emg.npy / train_labels.npy
            print('Using EMG-style file naming (train_emg / train_labels)')
            self.train_data  = self.dataset_path + 'train_emg.npy'
            self.train_label = self.dataset_path + 'train_labels.npy'
            self.val_data    = self.dataset_path + 'val_emg.npy'
            self.val_label   = self.dataset_path + 'val_labels.npy'
            self.test_data   = self.dataset_path + 'test_emg.npy'
            self.test_label  = self.dataset_path + 'test_labels.npy'
        elif os.path.exists(self.dataset_path + 'X_train_40Hz.npy'):
            suffix = '_40Hz'
            print(f'Using file suffix: "{suffix}"')
            self.train_data = self.dataset_path + f'X_train{suffix}.npy'
            self.train_label = self.dataset_path + f'y_train{suffix}.npy'
            self.val_data = self.dataset_path + f'X_val{suffix}.npy'
            self.val_label = self.dataset_path + f'y_val{suffix}.npy'
            self.test_data = self.dataset_path + f'X_test{suffix}.npy'
            self.test_label = self.dataset_path + f'y_test{suffix}.npy'
        elif glob.glob(os.path.join(self.dataset_path, 'X_*_train_*.npy')):
            # DALIA-style naming: X_DALIA_train_v2.npy / y_DALIA_train_v2.npy
            def _find_dalia(pattern):
                matches = [m for m in glob.glob(os.path.join(self.dataset_path, pattern)) if '_30s' not in m]
                if len(matches) != 1:
                    raise FileNotFoundError(f"Expected 1 match for '{pattern}' (excluding 30s) in {self.dataset_path}, found {len(matches)}: {matches}")
                return matches[0]
            print('Using DALIA-style file naming (X_*_train_* / y_*_train_*, excluding 30s)')
            self.train_data  = _find_dalia('X_*_train_*.npy')
            self.train_label = _find_dalia('y_*_train_*.npy')
            self.val_data    = _find_dalia('X_*_val_*.npy')
            self.val_label   = _find_dalia('y_*_val_*.npy')
            self.test_data   = _find_dalia('X_*_test_*.npy')
            self.test_label  = _find_dalia('y_*_test_*.npy')
        else:
            # Mimic-style naming: train_PPGs_*.npy / train_labels_*.npy
            def _find(pattern):
                matches = glob.glob(os.path.join(self.dataset_path, pattern))
                if len(matches) != 1:
                    raise FileNotFoundError(f"Expected 1 match for '{pattern}' in {self.dataset_path}, found {len(matches)}: {matches}")
                return matches[0]
            print('Using mimic-style file naming (train_PPGs_* / train_labels_*)')
            self.train_data  = _find('train_PPGs_*.npy')
            self.train_label = _find('train_labels_*.npy')
            self.val_data    = _find('val_PPGs_*.npy')
            self.val_label   = _find('val_labels_*.npy')
            self.test_data   = _find('test_PPGs_*.npy')
            self.test_label  = _find('test_labels_*.npy')

        self.model_path = config['model_path']
        self.task_name = config['task_name']
        self.n_channels = config['n_channels']

        # Auto-detect num_class from labels + build label remap (handles 1-indexed / non-contiguous labels)
        self.label_map = None
        if self.task_name == 'classification':
            all_labels = np.concatenate([
                np.load(self.train_label),
                np.load(self.val_label),
                np.load(self.test_label),
            ])
            unique_labels = np.unique(all_labels)
            self.num_class = len(unique_labels)
            self.label_map = {int(v): i for i, v in enumerate(unique_labels)}
            print(f'Auto-detected num_class: {self.num_class}, labels: {unique_labels}')
            if not (unique_labels.min() == 0 and unique_labels.max() == self.num_class - 1):
                print(f'  -> remapping labels to 0..{self.num_class-1}: {self.label_map}')
        else:
            self.num_class = config.get('num_class', 1)

        self.batch_size = config['batch_size']
        self.lr = config['lr']
        self.num_epochs = config['num_epochs']
        self.weight_decay = config['weight_decay']
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

        # Auto-set equal weights based on num_class
        self.weights = torch.ones(self.num_class, dtype=torch.float32).to(self.device)
        # Macro-F1 can legitimately be 0.0, especially in dry runs or hard
        # datasets, so the first classification epoch must still count.
        self.best_val = -1.0
        self.best_val_regression = 999999999999
        # Init shape matches what gets unpacked later (4-tuple for classification, scalar for regression)
        self.best_test = [0.0, 0.0, 0.0, 0.0] if self.task_name == 'classification' else 0.0
        self.best_test_preds = None   # raw preds at best val epoch
        self.best_test_labels = None  # raw labels at best val epoch
        self.freeze_encoder = config['freeze_encoder']
        self.save_model = config['save_model']
        self.dropout = config['dropout']
        self.early_stop_patience = int(config.get('early_stop_patience', 0))
        self.early_stop_min_epochs = int(config.get('early_stop_min_epochs', 0))
        self.max_batches = int(config.get('max_batches', 0))   # 0 = no cap (used by --dry_run)

        print('CUDA: ', torch.cuda.is_available())

        # Create output directory
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir = config['output_dir'] + self.timestamp
        os.makedirs(self.output_dir, exist_ok=True)
        config_path = os.path.join(self.output_dir, 'config.yaml')
        with open(config_path, 'w') as config_file:
            yaml.dump(config, config_file, default_flow_style=False)

        # Set up logging
        self.log_file = os.path.join(self.output_dir, 'training.log')
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        logging.basicConfig(filename=self.log_file, level=logging.INFO,
                            format='%(asctime)s - %(levelname)s - %(message)s')

        # Log initial configuration
        logging.info(f'Initialized Trainer with model: {self.model_path}')
        logging.info(datetime.now().strftime('%Y%m%d_%H%M%S'))
        logging.info(self.device)

        # Load data
        self.normalize = config.get('normalize', 'minmax')
        self.train_data_loader = get_data(self.train_data, self.train_label, self.batch_size, self.task_name, self.resample, self.resample_num, shuffle=True,  normalize=self.normalize, label_map=self.label_map)
        self.val_data_loader   = get_data(self.val_data,   self.val_label,   self.batch_size, self.task_name, self.resample, self.resample_num, shuffle=False, normalize=self.normalize, label_map=self.label_map)
        self.test_data_loader  = get_data(self.test_data,  self.test_label,  self.batch_size, self.task_name, self.resample, self.resample_num, shuffle=False, normalize=self.normalize, label_map=self.label_map)

        # Sample partitioning summary (for transparency / paper appendix)
        self._log_sample_partition()

        # Initialize model
        self.model = self._initialize_model()

        # Define loss function and optimizer
        if self.task_name == 'classification':
            if self.num_class == 2:
                self.criterion = torch.nn.CrossEntropyLoss(weight=self.weights)
            else:
                self.criterion = torch.nn.CrossEntropyLoss()
        else:
            self.criterion = torch.nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.scheduler = lr_scheduler.StepLR(self.optimizer, step_size=config['scheduler_step_size'], gamma=config['scheduler_gamma'])

    def _log_sample_partition(self):
        """Print + persist a per-split, per-class sample breakdown to dataset_stats.json."""
        info = {
            'methodology': self.methodology,
            'task_name': self.task_name,
            'freeze_encoder': self.freeze_encoder,
            'lr': self.lr,
            'dropout': self.dropout,
            'num_class': int(self.num_class),
            'label_map': self.label_map,
            'dataset_path': self.dataset_path,
            'splits': {},
        }
        for split, path_x, path_y in (
            ('train', self.train_data, self.train_label),
            ('val',   self.val_data,   self.val_label),
            ('test',  self.test_data,  self.test_label),
        ):
            try:
                x = np.load(path_x, mmap_mode='r')
                shape = list(x.shape); del x
            except Exception:
                shape = None
            try:
                y_raw = np.load(path_y)
            except Exception:
                y_raw = None
            if y_raw is not None and self.task_name == 'classification' and self.label_map is not None:
                y = np.array([self.label_map[int(v)] for v in y_raw], dtype=np.int64)
            else:
                y = y_raw
            n = int(len(y)) if y is not None else None
            per_class = ({int(c): int((y == c).sum()) for c in np.unique(y)}
                         if (y is not None and self.task_name == 'classification') else None)
            info['splits'][split] = {'shape': shape, 'n': n, 'per_class': per_class,
                                     'x_path': path_x, 'y_path': path_y}

        print('\n=== Sample partition ===')
        print(f"  task         : {self.task_name}")
        print(f"  setting      : {'LP (frozen backbone)' if self.freeze_encoder else 'FFT (full fine-tune)'}")
        print(f"  num_class    : {self.num_class}")
        print(f"  dataset_path : {self.dataset_path}")
        if self.label_map and (min(self.label_map.keys()) != 0 or max(self.label_map.keys()) != self.num_class - 1):
            print(f"  label_map    : {self.label_map}")
        for split, d in info['splits'].items():
            print(f"  {split:5s}  N={d['n']}  shape={d['shape']}  per_class={d['per_class']}")
        print('========================\n')

        with open(os.path.join(self.output_dir, 'dataset_stats.json'), 'w') as f:
            json.dump(info, f, indent=2)
        logging.info(f"Sample partition logged to dataset_stats.json")

    def _initialize_model(self):
        from uni2ts.model.moirai2 import Moirai2Module

        backbone = Moirai2Module.from_pretrained(self.model_path)
        backbone.train()

        model = Moirai2Wrapper(
            backbone=backbone,
            n_channels=self.n_channels,
            num_class=self.num_class,
            task_name=self.task_name,
            freeze_encoder=self.freeze_encoder,
            dropout=self.dropout,
        )
        model = model.to(self.device)

        for name, module in model.named_modules():
            if isinstance(module, nn.Dropout):
                module.p = self.dropout

        return model

    def _evaluate(self, dataloader):
        self.model.eval()
        all_labels = []
        all_preds = []
        with torch.no_grad():
            for i, (data, labels) in enumerate(dataloader):
                if self.max_batches > 0 and i >= self.max_batches:
                    break
                data, labels = data.to(self.device), labels.to(self.device)
                output = self.model(x_enc=data)
                if self.task_name == 'classification':
                    _, preds = torch.max(output.logits, dim=1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                else:
                    out = output.logits.cpu().numpy().reshape(-1)
                    all_preds.extend(out)
                    all_labels.extend(labels.cpu().numpy().reshape(-1))
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        if self.task_name == 'regression':
            return np.mean(np.abs(all_preds - all_labels))
        else:
            accuracy = accuracy_score(all_labels, all_preds)
            precision, recall, f_score, _ = precision_recall_fscore_support(
                all_labels, all_preds, average='macro', zero_division=0)
            return accuracy, precision, recall, f_score

    def _evaluate_raw(self, dataloader):
        """Returns raw (preds, labels) arrays for bootstrap CI computation."""
        self.model.eval()
        all_labels = []
        all_preds = []
        with torch.no_grad():
            for i, (data, labels) in enumerate(dataloader):
                if self.max_batches > 0 and i >= self.max_batches:
                    break
                data, labels = data.to(self.device), labels.to(self.device)
                output = self.model(x_enc=data)
                if self.task_name == 'classification':
                    _, preds = torch.max(output.logits, dim=1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                else:
                    out = output.logits.cpu().numpy().reshape(-1)
                    all_preds.extend(out)
                    all_labels.extend(labels.cpu().numpy().reshape(-1))
        return np.array(all_preds), np.array(all_labels)

    def _bootstrap_ci(self, all_preds, all_labels, n_bootstrap=1000, alpha=0.05):
        """Bootstrap resampling to compute SE and 95% CI for each metric."""
        n = len(all_labels)
        metrics_boot = []

        for _ in range(n_bootstrap):
            idx = np.random.choice(n, n, replace=True)
            preds_b = all_preds[idx]
            labels_b = all_labels[idx]

            if self.task_name == 'classification':
                acc = accuracy_score(labels_b, preds_b)
                prec, rec, f1, _ = precision_recall_fscore_support(
                    labels_b, preds_b, average='macro', zero_division=0)
                metrics_boot.append([acc, prec, rec, f1])
            else:
                mae = np.mean(np.abs(preds_b - labels_b))
                metrics_boot.append(mae)

        metrics_boot = np.array(metrics_boot)

        def _stats(vals):
            return {
                'mean': float(np.mean(vals)),
                'se': float(np.std(vals)),
                'ci_low': float(np.percentile(vals, 100 * alpha / 2)),
                'ci_high': float(np.percentile(vals, 100 * (1 - alpha / 2))),
            }

        if self.task_name == 'classification':
            names = ['accuracy', 'precision', 'recall', 'f1']
            return {name: _stats(metrics_boot[:, i]) for i, name in enumerate(names)}
        else:
            return {'mae': _stats(metrics_boot)}

    def train(self):
        train_loader = self.train_data_loader
        val_loader   = self.val_data_loader
        test_loader  = self.test_data_loader

        train_results = []
        val_results   = []
        test_results  = []

        epochs_since_improvement = 0
        stopped_at_epoch = self.num_epochs

        for epoch in tqdm(range(self.num_epochs), desc="Training Epochs"):
            self.model.train()
            ep_loss = []
            for i, (data, labels) in enumerate(train_loader):
                if self.max_batches > 0 and i >= self.max_batches:
                    break
                data, labels = data.to(self.device), labels.to(self.device)
                output = self.model(x_enc=data)
                loss = self.criterion(output.logits, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                ep_loss.append(loss.item())

            self.scheduler.step()
            improved_this_epoch = False

            if self.task_name == 'classification':
                train_accuracy, train_precision, train_recall, train_f_score = self._evaluate(train_loader)
                val_accuracy,   val_precision,   val_recall,   val_f_score   = self._evaluate(val_loader)
                test_accuracy,  test_precision,  test_recall,  test_f_score  = self._evaluate(test_loader)

                train_results.append([train_accuracy, train_precision, train_recall, train_f_score])
                val_results.append([val_accuracy, val_precision, val_recall, val_f_score])
                test_results.append([test_accuracy, test_precision, test_recall, test_f_score])

                np.save(os.path.join(self.output_dir, 'train_results.npy'), np.array(train_results))
                np.save(os.path.join(self.output_dir, 'val_results.npy'),   np.array(val_results))
                np.save(os.path.join(self.output_dir, 'test_results.npy'),  np.array(test_results))

                logging.info(f"Epoch {epoch+1}/{self.num_epochs}")
                logging.info(f"Training Loss: {np.mean(ep_loss):.3f}")
                logging.info(f"Train Accuracy: {train_accuracy:.3f}")
                logging.info(f"Train Precision (macro): {train_precision:.3f}")
                logging.info(f"Train Recall (macro): {train_recall:.3f}")
                logging.info(f"Train F1 Score: {train_f_score:.3f}")
                logging.info(f"Validation Accuracy: {val_accuracy:.3f}")
                logging.info(f"Validation Precision (macro): {val_precision:.3f}")
                logging.info(f"Validation Recall (macro): {val_recall:.3f}")
                logging.info(f"Validation F1 Score: {val_f_score:.3f}")
                logging.info(f"Test Accuracy: {test_accuracy:.3f}")
                logging.info(f"Test Precision (macro): {test_precision:.3f}")
                logging.info(f"Test Recall (macro): {test_recall:.3f}")
                logging.info(f"Test F1 Score: {test_f_score:.3f}")
                logging.info("-" * 30)

                if val_f_score > self.best_val:
                    improved_this_epoch = True
                    self.best_val = val_f_score
                    self.best_test = [test_accuracy, test_precision, test_recall, test_f_score]
                    self.best_test_preds, self.best_test_labels = self._evaluate_raw(test_loader)
                    acc_b, prec_b, rec_b, f1_b = self.best_test
                    print(f"NEW BEST | Acc={acc_b:.4f}  Precision(macro)={prec_b:.4f}  Recall(macro)={rec_b:.4f}  F1(macro)={f1_b:.4f}")
                    if self.save_model:
                        torch.save(self.model.state_dict(), os.path.join(self.output_dir, 'Moirai2_model.pth'))

                acc_b, prec_b, rec_b, f1_b = self.best_test
                logging.info(f"BEST TEST | Acc={acc_b:.4f}  Precision(macro)={prec_b:.4f}  Recall(macro)={rec_b:.4f}  F1(macro)={f1_b:.4f}")

            else:
                train_mae = self._evaluate(train_loader)
                val_mae   = self._evaluate(val_loader)
                test_mae  = self._evaluate(test_loader)

                train_results.append(train_mae)
                val_results.append(val_mae)
                test_results.append(test_mae)

                np.save(os.path.join(self.output_dir, 'train_results.npy'), np.array(train_results))
                np.save(os.path.join(self.output_dir, 'val_results.npy'),   np.array(val_results))
                np.save(os.path.join(self.output_dir, 'test_results.npy'),  np.array(test_results))

                logging.info(f"Epoch {epoch+1}/{self.num_epochs}")
                logging.info(f"Training Loss: {np.mean(ep_loss):.3f}")
                logging.info(f"Train MAE: {train_mae:.3f}")
                logging.info(f"Validation MAE: {val_mae:.3f}")
                logging.info(f"Test MAE: {test_mae:.3f}")
                logging.info("-" * 30)

                if val_mae < self.best_val_regression:
                    improved_this_epoch = True
                    self.best_val_regression = val_mae
                    self.best_test = test_mae
                    self.best_test_preds, self.best_test_labels = self._evaluate_raw(test_loader)
                    print(f"NEW BEST | Test MAE={self.best_test:.4f}")
                    if self.save_model:
                        torch.save(self.model.state_dict(), os.path.join(self.output_dir, 'Moirai2_model.pth'))

                logging.info(f"BEST TEST | MAE={self.best_test:.4f}")

            if improved_this_epoch:
                epochs_since_improvement = 0
            else:
                epochs_since_improvement += 1

            if (self.early_stop_patience > 0
                    and (epoch + 1) >= self.early_stop_min_epochs
                    and epochs_since_improvement >= self.early_stop_patience):
                stopped_at_epoch = epoch + 1
                msg = (f"Early stopping at epoch {stopped_at_epoch}/{self.num_epochs} "
                       f"(no val improvement for {self.early_stop_patience} epochs)")
                print(msg)
                logging.info(msg)
                break

        # ── Bootstrap CI / SE on best-val-epoch test predictions ────────────
        all_preds  = self.best_test_preds
        all_labels = self.best_test_labels
        ci_results = self._bootstrap_ci(all_preds, all_labels)

        logging.info("=" * 50)
        logging.info("FINAL TEST RESULTS WITH BOOTSTRAP CI (95%, n=1000)")
        if self.task_name == 'classification':
            for metric, vals in ci_results.items():
                logging.info(
                    f"{metric}: {vals['mean']:.4f}  SE={vals['se']:.4f}  "
                    f"95% CI=[{vals['ci_low']:.4f}, {vals['ci_high']:.4f}]"
                )
                print(
                    f"{metric}: {vals['mean']:.4f}  SE={vals['se']:.4f}  "
                    f"95% CI=[{vals['ci_low']:.4f}, {vals['ci_high']:.4f}]"
                )
        else:
            vals = ci_results['mae']
            logging.info(
                f"MAE: {vals['mean']:.4f}  SE={vals['se']:.4f}  "
                f"95% CI=[{vals['ci_low']:.4f}, {vals['ci_high']:.4f}]"
            )
            print(
                f"MAE: {vals['mean']:.4f}  SE={vals['se']:.4f}  "
                f"95% CI=[{vals['ci_low']:.4f}, {vals['ci_high']:.4f}]"
            )
        logging.info("=" * 50)

        with open(os.path.join(self.output_dir, 'bootstrap_ci_results.json'), 'w') as f:
            json.dump(ci_results, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Finetune a Moirai2 model.")
    parser.add_argument('--config_path', required=True, help="Path to the config yaml file.")
    parser.add_argument('--dataset', type=str, default=None,
                        help="Dataset folder name under the base path, e.g. stanford_dataset")
    parser.add_argument('--dry_run', action='store_true',
                        help="Smoke test: 1 epoch, 2 batches per split, early-stop disabled.")
    parser.add_argument('--max_batches', type=int, default=0,
                        help="Cap batches per epoch per split (0 = no cap). Forced to 2 by --dry_run.")
    arguments = parser.parse_args()
    config = read_yaml(arguments.config_path)

    if arguments.dataset:
        task_type = config.get('task_name', 'classification')
        base_data = f'/data/ywu/ppg_benchmark_dataset/{task_type}/'
        base_output = f'results_moirai2/ppg_benchmark_dataset/{task_type}/'
        config['dataset_path'] = base_data + arguments.dataset + '/'
        config['output_dir'] = base_output + arguments.dataset + '/'

    if arguments.dry_run:
        config['num_epochs'] = 1
        config['max_batches'] = max(arguments.max_batches, 2)
        config['early_stop_patience'] = 0
        print(f"[DRY RUN] num_epochs=1, max_batches={config['max_batches']}, early_stop disabled")
    elif arguments.max_batches > 0:
        config['max_batches'] = arguments.max_batches

    trainer = CustomTrainer(config)
    trainer.train()
