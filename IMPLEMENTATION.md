# Moirai2 ID/OOD Pipeline — Implementation Summary

End-to-end fine-tuning + OOD evaluation pipeline for Moirai2 on EMG datasets.
Designed for the NeurIPS-style protocol: 90/10 Pool A / Pool B split, three
experiments (ID, Zero-Shot OOD, Few-Shot OOD), each in two settings (LP, FFT).

---

## 1. Goal & Spec

| Item | Value |
|---|---|
| **Population split** | 90% subjects → Pool A (ID), 10% → Pool B (OOD) |
| **Per-segment preprocessing** | notch (50/60 Hz) → bandpass (20–500 Hz) → resample → per-segment per-channel z-score |
| **Target sampling rate** | 1000 Hz |
| **Experiment 1 (ID)** | Train on Pool A train, eval on Pool A test |
| **Experiment 2 (Zero-Shot OOD)** | Load ID ckpt, eval per Pool B subject (no training) |
| **Experiment 3 (Few-Shot OOD)** | Per Pool B subject × {5%, 10%}, fine-tune from ID ckpt |
| **Settings (each exp)** | LP (frozen backbone) + FFT (full fine-tune) |
| **Metrics** | Macro-F1 primary, Accuracy/Precision/Recall secondary, bootstrap 95% CI |
| **Foundation model** | `Salesforce/moirai-2.0-R-small` |

---

## 2. File Map

### New files

| File | Role |
|---|---|
| `prepare_dataset.py` | Dataset-independent preprocessing + Pool A concat |
| `make_configs.py` | Auto-generate per-dataset LP + FFT configs from `stats.json` (or fallback to npy inspection) |
| `run_zeroshot_ood.py` | Exp 2 — load ID ckpt, eval per Pool B subject |
| `run_fewshot_ood.py` | Exp 3 — adapt ID ckpt with stratified subset of Pool B subject's train set |
| `run_pipeline.sh` | One-dataset orchestrator: prep → ID-LP → ID-FFT → ZS-LP → ZS-FFT → FS-LP → FS-FFT (7 stages) |
| `run_all_datasets.sh` | Multi-dataset orchestrator: iterate over `$TIANHAO_ROOT/$PATTERN`, generate configs, call `run_pipeline.sh` per dataset |

### Modified files

| File | Change |
|---|---|
| `moirai2_trainer.py` | EMG file-naming branch (`train_emg.npy`); switched classification metrics to **macro-averaged**; added `normalize` config flag; labeled output (`Acc=… F1(macro)=…`) |
| `load_data.py` | `get_data` accepts `normalize` parameter (`'minmax'` legacy default, `'none'` skips since prep already z-scored); `min_max_normalize` returns zeros when range is 0; NaN guard via `np.nan_to_num` |

### Pre-existing (unchanged)

| File | Role |
|---|---|
| `args.py` | YAML config reader (`read_yaml`) |
| `run_all.sh` | Old PPG batch trainer (different from `run_all_datasets.sh`) |

---

## 3. Pipeline Stages (per dataset)

```
run_all_datasets.sh
  └─ make_configs.py             → writes config_<name>_lp.yaml + _fft.yaml
  └─ run_pipeline.sh
       ├─ [1/7] prepare_dataset.py     → per_subject/* + pool_a/*
       ├─ [2/7] moirai2_trainer.py LP  → results_moirai2/<name>/id_lp/<TS>/Moirai2_model.pth
       ├─ [3/7] moirai2_trainer.py FFT → results_moirai2/<name>/id_fft/<TS>/Moirai2_model.pth
       ├─ [4/7] run_zeroshot_ood.py LP  ckpt → results_moirai2/<name>/zs_lp/zeroshot_results.json
       ├─ [5/7] run_zeroshot_ood.py FFT ckpt → results_moirai2/<name>/zs_fft/zeroshot_results.json
       ├─ [6/7] run_fewshot_ood.py  LP  ckpt × {5%,10%} → results_moirai2/<name>/fs_lp/fewshot_results.json
       └─ [7/7] run_fewshot_ood.py  FFT ckpt × {5%,10%} → results_moirai2/<name>/fs_fft/fewshot_results.json
```

---

## 4. Output Layout

### Prep outputs (default `DATA_OUT_MODE=src` — colocated with raw data)

```
/data/hwu/tianhao_data/<DATASET>_processed/
├── subject01/ … subjectNN/        # original raw data, unchanged
├── stats.json                     # original (if present)
└── moirai2_prep/                  # ← NEW (added by prepare_dataset.py)
    ├── per_subject/
    │   └── subject*/
    │       ├── train_emg.npy   train_labels.npy
    │       ├── val_emg.npy     val_labels.npy
    │       ├── test_emg.npy    test_labels.npy
    │       └── stats.json
    ├── pool_a/
    │   ├── X_train.npy   y_train.npy
    │   ├── X_val.npy     y_val.npy
    │   └── X_test.npy    y_test.npy
    └── pool_summary.json          # {"pool_a": [...], "pool_b": [...]}
```

Override with `DATA_OUT_MODE=workspace` to put under `$ROOT/data_processed/<name>/` instead.

### Training/eval outputs

```
/data/hwu/workspace/Moirai2/results_moirai2/<name>/
├── id_lp/<TIMESTAMP>/
│   ├── Moirai2_model.pth          # trained checkpoint
│   ├── bootstrap_ci_results.json  # macro-F1 + CI
│   └── training.log
├── id_fft/<TIMESTAMP>/...
├── zs_lp/zeroshot_results.json
├── zs_fft/zeroshot_results.json
├── fs_lp/fewshot_results.json     # per (subject, ratio) entries
└── fs_fft/fewshot_results.json
```

Configs land at workspace root: `config_<name>_lp.yaml`, `config_<name>_fft.yaml`.

---

## 5. Auto-Skip Logic

`run_pipeline.sh` defaults to `AUTO_SKIP_DONE=1`: each stage skips itself if its
expected output already exists. Re-running `bash run_all_datasets.sh` after a
partial run resumes from where it stopped.

| Stage | Skip-if-exists marker |
|---|---|
| prep | `$DATA_OUT/pool_a/X_train.npy` |
| id_lp | any `$RES/id_lp/*/Moirai2_model.pth` |
| id_fft | any `$RES/id_fft/*/Moirai2_model.pth` |
| zs_lp | `$RES/zs_lp/zeroshot_results.json` |
| zs_fft | `$RES/zs_fft/zeroshot_results.json` |
| fs_lp | `$RES/fs_lp/fewshot_results.json` |
| fs_fft | `$RES/fs_fft/fewshot_results.json` |

### Override

| Var | Effect |
|---|---|
| `FORCE=1` | Re-run every stage regardless of existing outputs |
| `AUTO_SKIP_DONE=0` | Disable smart-skip (only explicit `SKIP_*` vars honored) |
| `SKIP_PREP=1` etc. | Skip a single stage explicitly (works alongside auto-skip) |

---

## 6. Configuration

`make_configs.py` writes two YAML files per dataset using a common template:

```yaml
# Common
downsample_ratio: 1
normalization: 'none'        # prep already z-scored
normalize: 'none'            # consumed by load_data.get_data
methodology: pool_a_id
resample: false
resample_num: 1000
dataset_path: <DATA_OUT>/pool_a/
model_path: Salesforce/moirai-2.0-R-small
task_name: classification
n_channels: <inferred>
num_class: <inferred>
weight: [1, 1, ...]
freeze_embedder: false
num_epochs: 100
weight_decay: 0.001
batch_size: 32
scheduler_step_size: 20
scheduler_gamma: 0.9
save_model: true             # need ckpts for Exp 2/3

# LP-specific
freeze_encoder: true
dropout: 0.1
lr: 0.001
output_dir: <RES>/id_lp/

# FFT-specific
freeze_encoder: false
dropout: 0.5
lr: 0.0001
output_dir: <RES>/id_fft/
```

`n_channels` / `num_class` resolution order:
1. `subject*/stats.json` → `n_channels`, `n_classes`
2. **Fallback**: load `train_emg.npy` and `train_labels.npy`, infer from shape & unique labels.

---

## 7. Usage

### Single dataset

```bash
# Default everything
bash run_pipeline.sh                              # ROSHAMBO defaults

# Custom dataset
DATASET=capgmyo_dba \
SRC_ROOT=/data/hwu/tianhao_data/CapgMyo_DBa_processed \
LP_CONFIG=config_capgmyo_dba_lp.yaml \
FFT_CONFIG=config_capgmyo_dba_fft.yaml \
  bash run_pipeline.sh
```

### All datasets

```bash
# Default: every */_processed dir under $TIANHAO_ROOT
bash run_all_datasets.sh

# Subset by glob
PATTERN='ROSHAMBO_processed' bash run_all_datasets.sh
PATTERN='*Myo*'              bash run_all_datasets.sh
PATTERN='!(ROSHAMBO_processed)' bash run_all_datasets.sh   # bash extglob

# Pass-through to run_pipeline.sh (forwarded to every dataset)
SKIP_PREP=1 SKIP_ID_LP=1 bash run_all_datasets.sh
FEWSHOT_RATIOS="0.05 0.10 0.20" FEWSHOT_EPOCHS=80 bash run_all_datasets.sh

# Force re-run everything
FORCE=1 bash run_all_datasets.sh

# Stop on first failure (default: continue with next dataset)
STOP_ON_ERROR=1 bash run_all_datasets.sh

# Keep manually-edited configs
REGEN_CONFIG=0 bash run_all_datasets.sh

# Put prep outputs in workspace (old behaviour) instead of colocated
DATA_OUT_MODE=workspace bash run_all_datasets.sh
```

### Common workflows

```bash
# 1. Did some datasets, want to add the rest later
bash run_all_datasets.sh                          # auto-resume (skips done datasets)

# 2. ROSHAMBO already finished prep + LP, want only the remaining stages
SKIP_PREP=1 SKIP_ID_LP=1 PATTERN='ROSHAMBO_processed' bash run_all_datasets.sh

# 3. Re-do only OOD (assume ID ckpts exist)
SKIP_PREP=1 SKIP_ID_LP=1 SKIP_ID_FFT=1 bash run_all_datasets.sh
```

---

## 8. Defensive Behaviors in `run_all_datasets.sh`

For every entry under `$TIANHAO_ROOT/$PATTERN`:

1. **Skip archives** (`*.tar.gz`, `*.tgz`, `*.tar`, `*.gz`, `*.zip`, `*.tar.bz2`, `*.tar.xz`, `*.7z`, `*.rar`).
2. **Skip non-directories** (regular files).
3. **Skip dirs without `subject*/` inside** (e.g. `emg2pose_splits_v2`).
4. **Continue on per-dataset failure** — track in `OK_LIST` / `FAIL_LIST`, print summary at end. Use `STOP_ON_ERROR=1` to abort instead.

---

## 9. EMG Preprocessing (per segment)

Implemented in `prepare_dataset.py:process_segment`:

```
for f0 in notch_freqs:                       # default [50, 60]
    if f0 < src_rate / 2:                    # auto-skip if above source Nyquist
        s = iirnotch(f0, Q=30) + filtfilt
s = butter_bandpass(low=20, high=min(500, src_nyq-1)) + sosfiltfilt
s = resample_poly(s, tgt_rate / src_rate)    # default tgt = 1000 Hz
s = (s - s.mean(axis=-1)) / (s.std(axis=-1) + 1e-8)   # per-segment per-channel z-score
```

Each segment processed independently → variable post-resample widths handled by
right-padding with zeros to per-subject max-W; pool A concat re-pads to global
max-W across Pool A subjects.

---

## 10. Three Experiments

### Exp 1 — In-Distribution (`moirai2_trainer.py`)

- **Input**: Pool A concatenated splits (`pool_a/X_train.npy` etc.)
- **LP**: backbone frozen, head + (optional) embedder trained
- **FFT**: all weights trainable
- Per-epoch logs train/val/test Acc, P/R/F1 (macro), saves best-val-F1 ckpt
- Output dir: `results_moirai2/<name>/{id_lp,id_fft}/<TIMESTAMP>/`

### Exp 2 — Zero-Shot OOD (`run_zeroshot_ood.py`)

- For each Pool B subject: load ID ckpt → forward on subject's test set → metrics + bootstrap CI
- Aggregate across Pool B subjects (skipped if only 1)
- No training
- Output: `zs_{lp,fft}/zeroshot_results.json`

### Exp 3 — Few-Shot OOD (`run_fewshot_ood.py`)

For each (Pool B subject) × (ratio in `--ratios`, default `0.05 0.10`):
1. Stratified sample of subject's train set (`max(min_per_class, round(ratio*N_c))` per class)
2. Fresh model loaded from `--base_ckpt` (the ID ckpt)
3. Fine-tune for `--fewshot_epochs` (default 50) with optimizer over `requires_grad=True` params (so LP track only updates head)
4. Track best-val-F1, restore those weights, evaluate on subject's test
5. Output: `fs_{lp,fft}/fewshot_results.json`

---

## 11. Environment Variables (cheatsheet)

| Var | Default | Where | Effect |
|---|---|---|---|
| `ROOT` | `/data/hwu/workspace/Moirai2` | both | workspace root |
| `TIANHAO_ROOT` | `/data/hwu/tianhao_data` | run_all | dataset source root |
| `PATTERN` | `*_processed` | run_all | glob inside TIANHAO_ROOT |
| `REGEN_CONFIG` | `1` | run_all | re-run make_configs.py |
| `STOP_ON_ERROR` | `0` | run_all | abort on first dataset failure |
| `NUM_EPOCHS` | `100` | run_all | passed to make_configs.py |
| `DATA_OUT_MODE` | `src` | run_all | `src` (colocated) or `workspace` |
| `PREP_SUBDIR` | `moirai2_prep` | run_all | subdir name when DATA_OUT_MODE=src |
| `DATASET` | `roshambo` | pipeline | dataset short name |
| `SRC_ROOT` | `…/ROSHAMBO_processed` | pipeline | dataset source dir |
| `DATA_OUT` | `$ROOT/data_processed/$DATASET` | pipeline | prep output dir |
| `RES` | `$ROOT/results_moirai2/$DATASET` | pipeline | results dir |
| `LP_CONFIG` / `FFT_CONFIG` | `config_${DATASET}_{lp,fft}.yaml` | pipeline | YAML paths |
| `AUTO_SKIP_DONE` | `1` | pipeline | smart-skip done stages |
| `FORCE` | `0` | pipeline | re-run all stages |
| `SKIP_PREP`, `SKIP_ID_LP`, `SKIP_ID_FFT`, `SKIP_ZS_LP`, `SKIP_ZS_FFT`, `SKIP_FS_LP`, `SKIP_FS_FFT` | `0` | pipeline | per-stage explicit skip |
| `FEWSHOT_RATIOS` | `"0.05 0.10"` | pipeline | space-separated floats |
| `FEWSHOT_EPOCHS` | `50` | pipeline | few-shot adaptation epochs |
| `ID_LP_CKPT` / `ID_FFT_CKPT` | auto-discovered (latest TS) | pipeline | pin a specific ID ckpt |

---

## 12. From Fine-Tuning Code → Training Logic

This section walks through what each script actually does, in execution order.
File:line references are absolute to the current repo.

### 12.1 Model — `Moirai2Wrapper` (`moirai2_trainer.py:25-109`)

A thin nn.Module that bolts a classification (or regression) head on top of the
pre-trained `Moirai2Module` backbone.

```
                input x_enc: [B, n_channels, seq_len]
                            │
                ┌───────────▼─────────────┐
                │  Front-pad to multiple  │   pad_len at L-side, zeros (line 53-55)
                │  of patch_size (=16)    │
                └───────────┬─────────────┘
                            │
                ┌───────────▼─────────────┐
                │  Reshape to per-channel │   [B*C, num_patches, patch_size]
                │  patches                │   (line 60-61)
                └───────────┬─────────────┘
                            │
                ┌───────────▼─────────────┐
                │  observed_mask          │   front-pad → False, real → True
                │                         │   (line 64-68)  ⚠ right-pad zeros
                │                         │   from prep are NOT marked unobs
                └───────────┬─────────────┘
                            │
                ┌───────────▼─────────────────────────────┐
                │  backbone.scaler → loc, scale           │   per-patch RevIN-ish
                │  scaled = (x - loc) / scale             │
                │  tokens = concat([scaled, observed])    │
                │  reprs = backbone.encoder(in_proj(...)) │   (line 82-96)
                └───────────┬─────────────────────────────┘
                            │  reprs: [B*C, num_patches, d_model]
                ┌───────────▼─────────────┐
                │  mean over patches      │   [B*C, d_model]
                │  reshape, mean over C   │   [B,   d_model]   (line 100-104)
                └───────────┬─────────────┘
                            │
                ┌───────────▼─────────────┐
                │  Dropout → Linear head  │   out_dim = num_class (line 106-107)
                └───────────┬─────────────┘
                            │
                  SimpleNamespace(logits=…)
```

**LP vs FFT switch**: `freeze_encoder=True` flips `requires_grad=False` on every
backbone parameter (`moirai2_trainer.py:37-39`). The head's `nn.Linear` is always
trainable; dropout is the only other always-on knob. So LP only updates the head
(plus the optional embedder if `freeze_embedder=False`).

### 12.1.1 Linear Probing (LP) — exactly what's frozen vs trainable

LP is **a single config flag away** from FFT — same `Moirai2Wrapper` class, same
forward path, same loss. The only difference is `freeze_encoder=True` in the
config, which triggers `moirai2_trainer.py:37-39`:

```python
if freeze_encoder:
    for param in self.backbone.parameters():
        param.requires_grad = False
```

After this:

```
Moirai2Wrapper                                              | Trainable in LP?
├── self.backbone (Moirai2Module)                           |
│   ├── scaler           (RevIN-style per-patch loc/scale)  | ✗ frozen
│   ├── in_proj          (token-embedding projector)        | ✗ frozen
│   └── encoder          (transformer stack)                | ✗ frozen
├── self.dropout_layer   (nn.Dropout, p=0.1 for LP)         | (no params)
└── self.head            (nn.Linear(d_model, num_class))    | ✓ TRAINABLE
```

**Trainable parameter count** (Moirai2-small, `d_model=384`, ROSHAMBO 3-class):

| Layer | Shape | Params |
|---|---|---|
| `head.weight` | `[3, 384]` | 1152 |
| `head.bias` | `[3]` | 3 |
| **Total** | | **1155** |

That's literally the entire LP capacity — 1155 floats over a frozen 27 M-param
backbone (Moirai2-small). For a 18-class dataset (e.g. NinaPro DB5),
trainable = 18 × 384 + 18 = **6930** params.

**FFT contrast**: with `freeze_encoder=False`, all backbone params unfreeze; the
trainable set becomes ~27 M + 1155 (or 27 M + 6930 etc.).

**Forward path is identical for LP and FFT** — see §12.1 for the shape walk-through:

```
x [B, C, T] → front-pad → reshape to [B*C, P, patch_size]
            → scaler/in_proj/encoder (frozen in LP)
            → mean over patches  → [B*C, d_model]
            → reshape & mean over channels → [B, d_model]
            → Dropout(0.1 for LP / 0.5 for FFT) → Linear → [B, num_class]
```

**Why the dropout differs** (`make_configs.py:78, 84`):
- LP `dropout=0.1` — small head, less risk of overfit, lighter regularization
- FFT `dropout=0.5` — full backbone unfrozen, much higher capacity, needs stronger regularization to avoid memorising the training set

**Why the LR differs** (`make_configs.py:79, 85`):
- LP `lr=0.001` — only training a Linear head, can use a higher LR
- FFT `lr=0.0001` — backbone is pretrained, large LR would destroy learned features; 10× smaller is the standard practice

**`freeze_embedder` config flag**: present in the YAMLs (`make_configs.py:35`) but
**not currently read** by `Moirai2Wrapper`. So it's a no-op today — the entire
`backbone` (which includes the embedder/in_proj) is frozen as one unit when
`freeze_encoder=True`. Open improvement: thread `freeze_embedder` through if we
ever want to fine-tune just the input projection while keeping the encoder
frozen.

**LP in few-shot context** (`run_fewshot_ood.py:160-164`):

```python
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=lr,
    weight_decay=config.get('weight_decay', 0.0),
)
```

The `filter(requires_grad, ...)` is what makes few-shot LP only update the head
even though we're calling Adam — frozen backbone params are filtered out of the
optimizer entirely (cleaner than relying on zero-gradient updates).

### 12.2 Training Loop — `CustomTrainer.train` (`moirai2_trainer.py:358-482`)

```
for epoch in range(num_epochs):                                  # line 367
    model.train()
    for data, labels in train_loader:                            # line 370
        out = model(x_enc=data)
        loss = criterion(out.logits, labels)                     # CE or MSE
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        ep_loss.append(loss.item())
    scheduler.step()                                             # StepLR (line 379)

    # Eval all 3 splits every epoch
    train_acc, train_p, train_r, train_f1 = _evaluate(train_loader)
    val_acc,   val_p,   val_r,   val_f1   = _evaluate(val_loader)
    test_acc,  test_p,  test_r,  test_f1  = _evaluate(test_loader)

    # All metrics: macro-averaged via sklearn (zero_division=0)        line 300-302

    # Append to lists; persist as .npy after every epoch                line 386-392

    if val_f1 > self.best_val:                                   # line 410
        self.best_val      = val_f1
        self.best_test     = (acc, p, r, f1)
        self.best_test_preds, self.best_test_labels = _evaluate_raw(test_loader)
        if save_model:
            torch.save(model.state_dict(), output_dir/Moirai2_model.pth)
        print("NEW BEST | Acc=… Precision(macro)=… Recall(macro)=… F1(macro)=…")

# After all epochs:
ci_results = _bootstrap_ci(best_test_preds, best_test_labels)    # line 455
# 1000 resamples × {accuracy, precision, recall, f1}
# Each metric: {mean, se, ci_low (2.5%), ci_high (97.5%)}
json.dump(ci_results, output_dir/bootstrap_ci_results.json)
```

**Key points**:
- **Best-val tracking**: model weights saved at the epoch with highest val Macro-F1, not at the last epoch.
- **Bootstrap CI** is computed on the **test predictions from the best-val epoch** (preds/labels are cached in `best_test_preds`/`best_test_labels` at line 413).
- **Per-epoch persistence**: `train_results.npy`, `val_results.npy`, `test_results.npy` are overwritten every epoch — full curve survives a crash.
- **Loss not saved** to disk — only logged to `training.log`. (Open improvement: save `train_losses.npy`.)
- **Optimizer**: Adam over `model.parameters()` (not filtered by `requires_grad`). For LP track this is harmless because frozen params have `requires_grad=False` so their grads are zero, but it does carry their state in the optimizer dict.

### 12.3 Zero-Shot OOD — `run_zeroshot_ood.py:main` (lines 102-172)

```
config = read_yaml(args.config_path)
model  = build_model(config, args.ckpt_path, device)   # rebuild + load_state_dict
                                                        # freeze_encoder/dropout from config
                                                        # → architecture must match ckpt

pool_b = json.load(pool_root/pool_summary.json)["pool_b"]   # or --pool_b_subjects override

for sub in pool_b:
    loader = get_data(
        per_subject/<sub>/test_emg.npy,
        per_subject/<sub>/test_labels.npy,
        normalize=config.get('normalize', 'minmax'),     # 'none' for our pipeline
    )
    preds, labels = evaluate(model, loader, device)      # forward only, no_grad
    ci = metrics_with_ci(preds, labels, n_bootstrap=1000)
    # ci[metric] = {point, boot_mean, se, ci_low, ci_high}

if len(pool_b) > 1:
    aggregate over concat(all subject preds, all labels)

json.dump({
    'subjects': {sub: {'n_test':…, 'metrics': ci}},
    'aggregate': {...},     # only if Pool B > 1 subject
}, output_dir/zeroshot_results.json)
```

**No training, no gradients.** Only `model.eval()` + `torch.no_grad()` forward
passes per Pool B subject's test split.

### 12.4 Few-Shot OOD — `run_fewshot_ood.py:main` (lines 80-184)

The most subtle script — runs an actual fine-tuning loop *for every (subject,
ratio) pair* starting from the same ID checkpoint each time.

```
for sub in pool_b:
    load   per_subject/<sub>/{train,val,test}_emg.npy + labels

    for ratio in args.ratios:                          # default [0.05, 0.10]
        # ── Stratified subset of subject's TRAIN ──────────────────
        sel = stratified_sample(y_train, ratio, min_per_class=1, rng)
        # per class c: k = max(min_per_class, round(ratio * N_c))
        # k = min(k, N_c), choose without replacement
        x_sub, y_sub = x_train[sel], y_train[sel]

        # ── Fresh model from base ckpt EACH iteration ─────────────
        model = build_model(config, args.base_ckpt, device)
        # freeze_encoder/dropout still from config → LP track stays LP, FFT stays FFT

        # ── Loaders (note bs_train clamped to dataset size) ──────
        bs_train = max(1, min(config.batch_size, len(x_sub)))
        train_loader = make_loader(x_sub, y_sub, bs_train, shuffle=True)
        val_loader   = make_loader(x_val,  y_val,  bs_eval,  shuffle=False)
        test_loader  = make_loader(x_test, y_test, bs_eval,  shuffle=False)

        # ── Optimizer over trainable params only ─────────────────
        optimizer = Adam(filter(requires_grad, model.parameters()),
                         lr=config.lr,
                         weight_decay=config.weight_decay)
        # ✱ This filter is what makes LP-fewshot only update the head ✱

        # ── Adaptation loop ──────────────────────────────────────
        best_val_f1, best_state = fine_tune(
            model, train_loader, val_loader,
            criterion=CE, optimizer, n_epochs=args.fewshot_epochs)

        # fine_tune() restores best-val-Macro-F1 weights at end (line 75-76)

        # ── Final eval on subject's TEST ─────────────────────────
        preds, labels = evaluate(model, test_loader, device)
        ci = metrics_with_ci(preds, labels, n_bootstrap=args.n_bootstrap)
        results['subjects'][sub]['ratios'][f"{ratio:.2f}"] = {
            'n_train_used': len(sel),
            'per_class_train': per_class,
            'best_val_f1': best_val_f1,
            'metrics': ci,
        }

json.dump(results, output_dir/fewshot_results.json)
```

**Key points**:
- **Fresh model per (subject, ratio)** — guarantees no cross-contamination of weights between fine-tunes (line 151).
- **`stratified_sample` with `min_per_class=1`** — for tiny ratios (e.g. 5% of 31 train segments = 1.55 → 1), this floor ensures every class has at least one example. Critical when ratio × N_c < 1.
- **`filter(requires_grad, …)` for the optimizer** — the only thing that distinguishes few-shot LP from few-shot FFT at runtime. The head is always trainable; backbone params are filtered out for LP because `freeze_encoder=True` was applied in `build_model` via the config.
- **`fine_tune` does best-val-F1 restoration** (`run_fewshot_ood.py:57-77`) — keeps a snapshot of model.state_dict() at the best-val epoch and reloads it before exit. So `evaluate(model, test_loader)` runs on best-val weights, not last-epoch weights. Mirrors what `moirai2_trainer.py` does for ID training.
- **Same ID base ckpt for both ratios within a subject** — ratios are independent runs, both starting from the ID checkpoint.

### 12.5 Where Each Script Saves What

| Script | Saves | Path |
|---|---|---|
| `prepare_dataset.py` | per-subject .npy + labels + stats.json | `<DATA_OUT>/per_subject/<sub>/` |
|  | Pool A concat .npy | `<DATA_OUT>/pool_a/` |
|  | top-level pool summary | `<DATA_OUT>/pool_summary.json` |
| `moirai2_trainer.py` | trained ckpt | `<output_dir>/<TS>/Moirai2_model.pth` |
|  | per-epoch metric arrays | `<output_dir>/<TS>/{train,val,test}_results.npy` |
|  | bootstrap CI | `<output_dir>/<TS>/bootstrap_ci_results.json` |
|  | training log | `<output_dir>/<TS>/training.log` |
|  | snapshot of config | `<output_dir>/<TS>/config.yaml` |
| `run_zeroshot_ood.py` | per-subject + (optional) aggregate metrics with CI | `<output_dir>/zeroshot_results.json` |
| `run_fewshot_ood.py` | per (subject, ratio) metrics + best_val_f1 + per-class train counts | `<output_dir>/fewshot_results.json` |

### 12.6 Data Flow End-to-End (one dataset, one setting)

```
raw .npy (variable widths, raw rate)
    │
    │ prepare_dataset.py
    │   notch → bandpass → resample(1000Hz) → per-segment z-score
    │   per-subject pad-right to local max-W
    │   pool_a pad-right to global max-W across Pool A
    ▼
data/per_subject/*.npy               data/pool_a/X_*.npy
    │                                       │
    │ get_data (load_data.py)               │ get_data
    │  normalize='none'                     │  normalize='none'
    │  task='classification'                │  task='classification'
    ▼                                       ▼
DataLoader (Pool B test)             DataLoader (train/val/test)
    │                                       │
    │  used by ZS / FS                      │  used by ID training
    │                                       │
    │ ┌─────────────────────────────────────┘
    │ │
    ▼ ▼
Moirai2Wrapper.forward
    front-pad → patch → backbone → mean-pool → head
    │
    ▼
logits  →  CE loss / argmax → metrics → (best-val ckpt for ID; CI for all)
```

---

## 13. Spec Compliance Matrix (vs Tianhao's email)

Direct mapping from each requirement in Tianhao's brief to its implementation
(or to the explicit gap, if any).

### Part 1 — Preprocessing Pipeline

| # | Spec | Status | Where |
|---|---|---|---|
| 1.1 | Time-series only, no STFT/spectrogram | ✅ | `prepare_dataset.py:process_segment` — only 1D filters + per-axis ops |
| 1.2 | **Resample to 1000 Hz** | ✅ | `prepare_dataset.py:55-61` (`resample_to`) — `tgt_rate=1000.0` default at line 255 |
| 1.3 | **Bandpass 20–500 Hz** | ⚠️ Conditional | `prepare_dataset.py:50-52` — defaults to `bp_low=20, bp_high=500`. **Auto-clamps `bp_high` to `src_nyquist - 1` when source rate < 1002 Hz** (line 162). E.g. ROSHAMBO @ 200 Hz → effective 20–99 Hz. Cannot do otherwise (filter design constraint), but the result deviates from the literal 500 Hz spec for low-rate sources. |
| 1.4 | **Notch 50 + 60 Hz** | ✅ | `prepare_dataset.py:45-47` (`apply_notch`) — both 50 & 60 Hz applied if `< src_nyquist`. Default `notch=[50, 60]`, `notch_q=30`. |
| 1.5 | **Instance z-score (per 3-s window, per channel, NOT global)** | ✅ | `prepare_dataset.py:71-73` — `mean` and `std` computed `axis=-1, keepdims=True` per `(C, W)` segment. Order across segments has no effect. |
| 1.6 | Save as `.npy` | ✅ | `prepare_dataset.py:197-198` — per-subject; line 227-228 — Pool A concat |
| 1.7 | **3-second segment length** | ⚠️ Inherits from source | We process whatever segment length the source provides. ROSHAMBO segments are ~1.75–2.0 s as stored. We do NOT crop/pad to enforce 3 s. After 1000 Hz resample, lengths jitter (1755–2020 samples). Right-zero-padded to local max-W per subject, then to global max-W in pool concat. |

### Part 2 — Splitting

| # | Spec | Status | Where |
|---|---|---|---|
| 2.1 | **Population split: Pool A 90% / Pool B 10% by subject** | ✅ | `prepare_dataset.py:238-241` (`split_pools`) — `pool_a_ratio=0.9` default. Subjects sorted alphabetically, first `round(0.9·N)` → A, rest → B. Persisted to `pool_summary.json`. |
| 2.2 | **Temporal split: 70 / 15 / 15 train/val/test for every subject in both pools** | ⚠️ **Inherited from upstream** | We do NOT perform the temporal split. We **assume** source data is already split as `<sub>/{train,val,test}_emg.npy + _labels.npy`. ROSHAMBO source has 31/7/7 segments per subject ≈ 69/15.5/15.5 %, which matches Tianhao's spec. Other datasets must be verified. |
| 2.3 | "Pool B subjects also need 70/15/15 (used for few-shot adaptation)" | ✅ | Few-shot: `run_fewshot_ood.py:127-141` reads `<sub>/{train,val,test}_emg.npy` per Pool B subject. Train used for the 5%/10% subset, val for early-stopping during adaptation, test for final eval. |

### Part 3 — Three Core Experiments × LP/FFT

| # | Spec | Status | Where |
|---|---|---|---|
| 3.1 | **Exp 1 ID: concat ALL Pool A train, single training set** | ✅ | `prepare_dataset.py:211-235` (`build_pool_concat`) → writes `pool_a/X_train.npy`. `moirai2_trainer.py` reads it via `dataset_path`. |
| 3.2 | Exp 1 eval on Pool A combined test | ✅ | `pool_a/X_test.npy`/`y_test.npy` is the val + test loader source. Train + val + test all from Pool A concat. |
| 3.3 | **Exp 1 train both ID-LP and ID-FFT** | ✅ | Two separate configs (`config_<name>_lp.yaml`, `config_<name>_fft.yaml`) → two `moirai2_trainer.py` invocations (stages [2/7] and [3/7] in `run_pipeline.sh`). LP: `freeze_encoder=True, dropout=0.1, lr=0.001`. FFT: `freeze_encoder=False, dropout=0.5, lr=0.0001`. |
| 3.4 | **Exp 2 zero-shot: take ID-LP and ID-FFT, eval on Pool B test, NO additional training** | ✅ | `run_zeroshot_ood.py:55-64` (`evaluate`) — `model.eval()` + `torch.no_grad()`. Uses `pool_summary.json["pool_b"]` directly. Stages [4/7] and [5/7]. |
| 3.5 | **Exp 3 few-shot: per-subject, 5% and 10% of that subject's train** | ✅ | `run_fewshot_ood.py:37-46` (`stratified_sample`) — `max(min_per_class=1, round(ratio·N_c))` per class. Default ratios `[0.05, 0.10]`. |
| 3.6 | Exp 3 adapt **base** ID-LP / ID-FFT models, eval on that subject's test | ✅ | `run_fewshot_ood.py:151` rebuilds fresh model from `--base_ckpt` for every (subject, ratio). LP track keeps `freeze_encoder=True` from config so optimizer (line 160-164, `filter(requires_grad,...)`) only updates the head. Stages [6/7] and [7/7]. |
| 3.7 | "Few-shot LP" + "Few-shot FFT" (both tracks) | ✅ | Two invocations of `run_fewshot_ood.py` — one with `LP_CONFIG` + `id_lp` ckpt, one with `FFT_CONFIG` + `id_fft` ckpt. |

### Part 4 — Metrics

| # | Spec | Status | Where |
|---|---|---|---|
| 4.1 | **Macro-F1 primary** | ✅ | `moirai2_trainer.py:300-302, 335-336`; `run_zeroshot_ood.py:67-70`; `run_fewshot_ood.py` (via `macro_metrics` import) — all use `precision_recall_fscore_support(..., average='macro', zero_division=0)`. Best-val ckpt is selected by val Macro-F1 (`moirai2_trainer.py:410`). |
| 4.2 | **Accuracy secondary** | ✅ | `accuracy_score` reported alongside in every script. |
| 4.3 | (implicit) Bootstrap CI for inferential claims | ✅ added | 1000 resamples × 95% CI for all four metrics in all three experiments. Reported as `{point/mean, se, ci_low (2.5%), ci_high (97.5%)}`. Persisted to JSON in every output dir. |

### Per-Dataset Status

| Dataset | Configs | ID-LP | ID-FFT | ZS-LP | ZS-FFT | FS-LP | FS-FFT |
|---|---|---|---|---|---|---|---|
| ROSHAMBO | ✅ | ✅ | (re-runs auto-skip) | ✅ | ✅ | ✅ | ✅ |
| PINCH | ✅ | ✅ | ✅ | (depends on actual run) | … | … | … |
| CapgMyo_DBa | ✅ after fix | needs `--src_rate` for prep | … | … | … | … | … |
| NinaPro_DB1–5 | ✅ after fix | needs `--src_rate` for prep | … | … | … | … | … |
| SIAT_LLMD | ✅ after fix | needs `--src_rate` for prep | … | … | … | … | … |

Use `bash run_all_datasets.sh` to run/resume — auto-skip will pick up exactly where it left off based on the file markers in §5.

### Known Deviations from Spec (require attention)

1. **Bandpass upper edge** (1.3): For ROSHAMBO and any other source < 1002 Hz, upper edge is auto-clamped to source-Nyquist - 1. This is unavoidable (cannot bandpass above Nyquist). For these datasets the resample to 1000 Hz is upsampling without information above source-Nyquist.
2. **3-second windows** (1.7): Inherited from source — not enforced. ROSHAMBO ≈ 1.75–2 s.
3. **Temporal 70/15/15 split** (2.2): Inherited from source. Verify upstream for each dataset.
4. **Source sampling rate metadata** (blocking for 7 datasets): Datasets without `stats.json` cannot be prep'd until `--src_rate` is wired in. See §14 issue #1.

---

## 14. Open Issues / TODOs

| # | Issue | Status |
|---|---|---|
| 1 | Datasets without `stats.json` need `--src_rate` for prep (cannot infer from signal alone) | **Pending**: add `DATASET_SRC_RATES` map to `run_all_datasets.sh`, or have Tianhao add `stats.json` to each dataset |
| 2 | ROSHAMBO source rate is 200 Hz vs 1000 Hz target — bandpass auto-clamps upper edge to 99 Hz; upsampling adds no info > 100 Hz | Flagged — open question whether raw higher-rate ROSHAMBO exists |
| 3 | Pool B = 1 subject for ROSHAMBO (10 subj × 0.1 = 1) → Exp 3 = 1 × 2 × 2 = 4 runs (statistically thin) | Flagged — could switch to 80/20 or 70/30 split |
| 4 | Right-padding zeros at end of variable-width segments — `Moirai2Wrapper` only marks front-padding as unobserved | Flagged — kept for now |
| 5 | Regression mode still has NaN issues on val/test; all four prior fixes were reverted on user request | Won't-fix per user preference |

---

## 13. Conventions

- **Subject naming**: `subject01`, `subject_01`, `subjectNN` all caught by glob `subject*`.
- **Pool split**: deterministic — first `round(0.9 × N)` subjects → Pool A, rest → Pool B. Subjects sorted alphabetically.
- **Few-shot stratification**: `stratified_sample(labels, ratio, min_per_class=1, rng)` ensures every class has ≥1 example.
- **Metrics**: `precision_recall_fscore_support(..., average='macro', zero_division=0)`. Bootstrap CI over 1000 resamples.
- **Checkpoint discovery**: `ls -1dt "$RES/id_lp"/*/ | head -1` picks latest timestamped run.

---

## 14. Quickstart

```bash
cd /data/hwu/workspace/Moirai2

# Run everything for everything (resumable)
bash run_all_datasets.sh

# Watch the summary at the end:
#   OK   (N): - dataset1 - dataset2 ...
#   FAIL (N): - dataset3 (config) - dataset4 (pipeline rc=1) ...

# Drill into a single dataset's results:
ls results_moirai2/roshambo/
cat results_moirai2/roshambo/zs_lp/zeroshot_results.json | python -m json.tool | head -40
```
