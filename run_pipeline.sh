#!/usr/bin/env bash
# Orchestrate the full ID/OOD pipeline for one dataset.
#
# Stages (in order, all ON per spec — every experiment runs both LP and FFT tracks):
#   1. prep   – preprocessing + Pool concat at LP_SPLIT_PCT% AND FFT_SPLIT_PCT%
#   2. id_lp  – Exp 1: ID Linear Probing on pool_${LP_SPLIT_PCT}/ (default 90%)
#   3. id_fft – Exp 1: ID Full Fine-Tuning on pool_${FFT_SPLIT_PCT}/ (default 85%)
#   4. zs_lp  – Exp 2: Zero-Shot OOD using LP ckpt + 10% holdout (LP track Pool B)
#   5. zs_fft – Exp 2: Zero-Shot OOD using FFT ckpt + 15% holdout (FFT track Pool B)
#   6. fs_lp  – Exp 3: Few-Shot OOD adapt LP ckpt with K samples/class from each Pool B subject
#   7. fs_fft – Exp 3: Few-Shot OOD adapt FFT ckpt with K samples/class from each Pool B subject
#
# Per spec: every experiment runs both LP and FFT tracks.
# Few-shot uses K-shot-per-class by default (FEWSHOT_K_PER_CLASS=5).
#
# Each stage is auto-skipped if its expected output already exists (AUTO_SKIP_DONE=1
# default). Use FORCE=1 to re-run everything regardless of existing outputs.
#
# Usage:
#   bash run_pipeline.sh                              # run everything (resumable)
#   FORCE=1 bash run_pipeline.sh                      # re-run all stages, ignore prior outputs
#   SKIP_PREP=1 bash run_pipeline.sh                  # skip stage 1 explicitly
#   SKIP_ID_LP=1 SKIP_ID_FFT=1 bash run_pipeline.sh   # only OOD stages
#   AUTO_SKIP_DONE=0 bash run_pipeline.sh             # disable smart-skip (only SKIP_* honored)
#   PREPROCESSED=0 bash run_pipeline.sh               # source data is RAW; apply notch/bandpass/resample
#                                                     # (default PREPROCESSED=1: source is Tianhao-processed)
#
# Override paths via env vars:
#   DATASET=capgmyo SRC_ROOT=/data/hwu/tianhao_data/CapgMyo_DBa_processed \
#       LP_CONFIG=config_capgmyo_lp.yaml FFT_CONFIG=config_capgmyo_fft.yaml \
#       bash run_pipeline.sh
#
# Latest-checkpoint discovery uses `ls -1dt` on the timestamped output dirs
# created by moirai2_trainer.py. To pin a specific run, set ID_LP_CKPT / ID_FFT_CKPT
# directly in the env before invoking.

set -euo pipefail

# ─── Configuration (override via env) ────────────────────────────────
ROOT=${ROOT:-/data/hwu/workspace/Moirai2}
DATASET=${DATASET:-roshambo}
SRC_ROOT=${SRC_ROOT:-/data/hwu/tianhao_data/ROSHAMBO_processed}

DATA_OUT=${DATA_OUT:-$ROOT/data_processed/$DATASET}
RES=${RES:-$ROOT/results_moirai2/$DATASET}

LP_CONFIG=${LP_CONFIG:-$ROOT/config_${DATASET}_lp.yaml}
FFT_CONFIG=${FFT_CONFIG:-$ROOT/config_${DATASET}_fft.yaml}

SKIP_PREP=${SKIP_PREP:-0}
SKIP_ID_LP=${SKIP_ID_LP:-0}
SKIP_ID_FFT=${SKIP_ID_FFT:-0}
# Per spec: every experiment runs both LP and FFT tracks.
SKIP_ZS_LP=${SKIP_ZS_LP:-0}
SKIP_ZS_FFT=${SKIP_ZS_FFT:-0}
SKIP_FS_LP=${SKIP_FS_LP:-0}
SKIP_FS_FFT=${SKIP_FS_FFT:-0}

# Split percentages per task (must match what make_configs.py wrote into the configs).
# LP defaults to 90% ID / 10% OOD; FFT defaults to 85% ID / 15% OOD.
LP_SPLIT_PCT=${LP_SPLIT_PCT:-90}
FFT_SPLIT_PCT=${FFT_SPLIT_PCT:-85}

# When 1, every stage auto-skips itself if its expected output already exists.
# Set FORCE=1 to ignore prior outputs and re-run everything regardless.
AUTO_SKIP_DONE=${AUTO_SKIP_DONE:-1}
FORCE=${FORCE:-0}

FEWSHOT_RATIOS=${FEWSHOT_RATIOS:-"0.05 0.10"}
FEWSHOT_EPOCHS=${FEWSHOT_EPOCHS:-50}
# K-shot per class is the default per spec #4 ("five samples" = 5 per class, EMG convention).
# Set FEWSHOT_K_PER_CLASS="" to disable per-class mode and fall back to FEWSHOT_RATIOS.
FEWSHOT_K_PER_CLASS=${FEWSHOT_K_PER_CLASS-5}

if [[ -n "$FEWSHOT_K_PER_CLASS" ]]; then
    FS_SAMPLE_FLAGS=(--shots_per_class $FEWSHOT_K_PER_CLASS)
else
    FS_SAMPLE_FLAGS=(--ratios $FEWSHOT_RATIOS)
fi

# Set PREPROCESSED=1 if source data is already filtered + resampled to 1000 Hz
# (Tianhao's *_processed/ directories). Skips notch/bandpass/resample in prep.
PREPROCESSED=${PREPROCESSED:-1}

# DRY_RUN=1 → forward --dry_run to trainer / zeroshot scripts.
# Trainer: 1 epoch, 2 batches per split, early-stop disabled.
# Zeroshot: 1st OOD subject only, 2 batches, n_bootstrap=10.
DRY_RUN=${DRY_RUN:-0}
DRY_FLAGS=()
[[ "$DRY_RUN" == "1" ]] && DRY_FLAGS+=(--dry_run)

ts() { date '+%Y-%m-%d %H:%M:%S'; }
banner() { echo; echo "─── [$(ts)] $* ───"; }

# Returns 0 (true) if the stage should be skipped because output already exists.
done_marker_present() {
    local marker="$1"
    [[ "$FORCE" == "1" ]] && return 1
    [[ "$AUTO_SKIP_DONE" == "1" && -e "$marker" ]]
}

# True if any timestamped subdir under $1 contains Moirai2_model.pth.
ckpt_exists_under() {
    local root="$1"
    [[ -d "$root" ]] || return 1
    compgen -G "$root"/*/Moirai2_model.pth >/dev/null
}

# True if any timestamped subdir under $1 contains a completed run
# (bootstrap_ci_results.json — written only after the full training loop succeeds).
results_exist_under() {
    local root="$1"
    [[ -d "$root" ]] || return 1
    compgen -G "$root"/*/bootstrap_ci_results.json >/dev/null
}

# Returns 0 (true) if the given pool split has at least one OOD subject in pool_summary.json.
# Used to gracefully skip ZS/FS stages on tiny datasets (1-subject) where Pool B is empty.
has_ood_subjects() {
    local pct="$1"
    local summary="$DATA_OUT/pool_summary.json"
    [[ -f "$summary" ]] || return 1
    python -c "
import json, sys
with open('$summary') as f:
    s = json.load(f)
ood = s.get('splits', {}).get('$pct', {}).get('ood', [])
sys.exit(0 if len(ood) > 0 else 1)
" 2>/dev/null
}

# Picks the latest timestamped dir under $1 that has BOTH a ckpt and a results JSON.
# Falls back to latest with just a ckpt if none with results (legacy runs).
latest_completed_ckpt() {
    local root="$1"
    local d
    for d in $(ls -1dt "$root"/*/ 2>/dev/null); do
        if [[ -f "$d/bootstrap_ci_results.json" && -f "$d/Moirai2_model.pth" ]]; then
            echo "${d}Moirai2_model.pth"
            return 0
        fi
    done
    # Fallback: latest with any ckpt
    local latest
    latest=$(ls -1dt "$root"/*/ 2>/dev/null | head -1)
    [[ -n "$latest" ]] && echo "${latest}Moirai2_model.pth"
}

cd "$ROOT"
echo "Workspace : $ROOT"
echo "Dataset   : $DATASET"
echo "Src root  : $SRC_ROOT"
echo "Data out  : $DATA_OUT"
echo "Results   : $RES"
echo "LP config : $LP_CONFIG"
echo "FFT config: $FFT_CONFIG"

# ─── 1. Preprocess ──────────────────────────────────────────────────
if [[ "$SKIP_PREP" == "1" ]]; then
    :
elif done_marker_present "$DATA_OUT/pool_${LP_SPLIT_PCT}/X_train.npy" && \
     done_marker_present "$DATA_OUT/pool_${FFT_SPLIT_PCT}/X_train.npy"; then
    :
else
    banner "[1/7] Preprocess + Pool ${LP_SPLIT_PCT}/${FFT_SPLIT_PCT} concat"
    PREP_FLAGS=()
    [[ "$PREPROCESSED" == "1" ]] && PREP_FLAGS+=(--preprocessed)
    python prepare_dataset.py --src_root "$SRC_ROOT" --out_root "$DATA_OUT" \
        --split_pcts ${LP_SPLIT_PCT} ${FFT_SPLIT_PCT} "${PREP_FLAGS[@]}"
fi

# ─── 2. Exp 1: ID Linear Probing ────────────────────────────────────
if [[ "$SKIP_ID_LP" == "1" ]]; then
    :
elif results_exist_under "$RES/id_lp"; then
    :
else
    banner "[2/7] Exp 1 — ID Linear Probing"
    python moirai2_trainer.py --config_path "$LP_CONFIG" "${DRY_FLAGS[@]}"
fi
ID_LP_CKPT=${ID_LP_CKPT:-$(latest_completed_ckpt "$RES/id_lp")}
[[ -f "$ID_LP_CKPT" ]] || { echo "ID-LP ckpt not found: $ID_LP_CKPT"; exit 1; }
echo "  -> ID-LP ckpt: $ID_LP_CKPT"

# ─── 3. Exp 1: ID Full Fine-Tuning ──────────────────────────────────
if [[ "$SKIP_ID_FFT" == "1" ]]; then
    :
elif results_exist_under "$RES/id_fft"; then
    :
else
    banner "[3/7] Exp 1 — ID Full Fine-Tuning"
    python moirai2_trainer.py --config_path "$FFT_CONFIG" "${DRY_FLAGS[@]}"
fi
ID_FFT_CKPT=${ID_FFT_CKPT:-$(latest_completed_ckpt "$RES/id_fft")}
[[ -f "$ID_FFT_CKPT" ]] || { echo "ID-FFT ckpt not found: $ID_FFT_CKPT"; exit 1; }
echo "  -> ID-FFT ckpt: $ID_FFT_CKPT"

# ─── 4. Exp 2: Zero-Shot OOD (LP) ───────────────────────────────────
if [[ "$SKIP_ZS_LP" == "1" ]]; then
    :
elif ! has_ood_subjects "$LP_SPLIT_PCT"; then
    :
elif done_marker_present "$RES/zs_lp/zeroshot_results.json"; then
    :
else
    banner "[4/7] Exp 2 — Zero-Shot OOD (LP)"
    python run_zeroshot_ood.py \
        --config_path "$LP_CONFIG" \
        --ckpt_path   "$ID_LP_CKPT" \
        --pool_root   "$DATA_OUT" \
        --split_pct   ${LP_SPLIT_PCT} \
        --output_dir  "$RES/zs_lp" \
        "${DRY_FLAGS[@]}"
fi

# ─── 5. Exp 2: Zero-Shot Cross-Subject (FFT) — uses FFT model + 15% holdout ──
if [[ "$SKIP_ZS_FFT" == "1" ]]; then
    :
elif ! has_ood_subjects "$FFT_SPLIT_PCT"; then
    :
elif done_marker_present "$RES/zs_fft/zeroshot_results.json"; then
    :
else
    banner "[5/7] Exp 2 — Zero-Shot Cross-Subject Generalization (FFT model)"
    python run_zeroshot_ood.py \
        --config_path "$FFT_CONFIG" \
        --ckpt_path   "$ID_FFT_CKPT" \
        --pool_root   "$DATA_OUT" \
        --split_pct   ${FFT_SPLIT_PCT} \
        --output_dir  "$RES/zs_fft" \
        "${DRY_FLAGS[@]}"
fi

# ─── 6. Exp 3: Few-Shot OOD (LP) ────────────────────────────────────
if [[ "$SKIP_FS_LP" == "1" ]]; then
    :
elif ! has_ood_subjects "$LP_SPLIT_PCT"; then
    :
elif done_marker_present "$RES/fs_lp/fewshot_results.json"; then
    :
else
    banner "[6/7] Exp 3 — Few-Shot OOD (LP)"
    python run_fewshot_ood.py \
        --config_path    "$LP_CONFIG" \
        --base_ckpt      "$ID_LP_CKPT" \
        --pool_root      "$DATA_OUT" \
        --split_pct      ${LP_SPLIT_PCT} \
        "${FS_SAMPLE_FLAGS[@]}" \
        --fewshot_epochs "$FEWSHOT_EPOCHS" \
        --output_dir     "$RES/fs_lp" \
        "${DRY_FLAGS[@]}"
fi

# ─── 7. Exp 3: Few-Shot OOD (FFT) ───────────────────────────────────
if [[ "$SKIP_FS_FFT" == "1" ]]; then
    :
elif ! has_ood_subjects "$FFT_SPLIT_PCT"; then
    :
elif done_marker_present "$RES/fs_fft/fewshot_results.json"; then
    :
else
    banner "[7/7] Exp 3 — Few-Shot OOD (FFT)"
    python run_fewshot_ood.py \
        --config_path    "$FFT_CONFIG" \
        --base_ckpt      "$ID_FFT_CKPT" \
        --pool_root      "$DATA_OUT" \
        --split_pct      ${FFT_SPLIT_PCT} \
        "${FS_SAMPLE_FLAGS[@]}" \
        --fewshot_epochs "$FEWSHOT_EPOCHS" \
        --output_dir     "$RES/fs_fft" \
        "${DRY_FLAGS[@]}"
fi

banner "ALL DONE"
echo "Results under: $RES"
echo "  Exp 1 ID-LP   : $RES/id_lp/<TS>/  (ckpt + bootstrap_ci_results.json + training.log)"
echo "  Exp 1 ID-FFT  : $RES/id_fft/<TS>/"
echo "  Exp 2 ZS-LP   : $RES/zs_lp/zeroshot_results.json"
echo "  Exp 2 ZS-FFT  : $RES/zs_fft/zeroshot_results.json"
echo "  Exp 3 FS-LP   : $RES/fs_lp/fewshot_results.json"
echo "  Exp 3 FS-FFT  : $RES/fs_fft/fewshot_results.json"
