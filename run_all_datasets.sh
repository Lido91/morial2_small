#!/usr/bin/env bash
# Run the full ID/OOD pipeline for every dataset under TIANHAO_ROOT matching PATTERN.
#
# For each matching dataset directory:
#   1. Derive a short name (e.g. ROSHAMBO_processed -> roshambo)
#   2. Auto-generate config_<name>_{lp,fft}.yaml from the dataset's stats.json
#   3. Run the full pipeline (run_pipeline.sh) for that dataset
#
# By default, continues to the next dataset on failure.
#
# Usage:
#   bash run_all_datasets.sh                              # all dataset dirs (auto-filtered)
#   PATTERN='ROSHAMBO_processed' bash run_all_datasets.sh # one dataset
#   PATTERN='*Myo*' bash run_all_datasets.sh              # subset by glob
#   PATTERN='*_processed' bash run_all_datasets.sh        # restrict to _processed only
#   STOP_ON_ERROR=1 bash run_all_datasets.sh              # stop on first failure
#   REGEN_CONFIG=0 bash run_all_datasets.sh               # keep manually-edited configs
#   DATA_OUT_MODE=workspace bash run_all_datasets.sh      # prep -> $ROOT/data_processed/<name>/
#   PREP_SUBDIR=prep_v2 bash run_all_datasets.sh          # change colocated subdir name
#   FORCE=1 bash run_all_datasets.sh                      # ignore prior outputs in results_moirai2/, re-run all stages
#
# Each pipeline stage auto-skips itself when its output already exists
# (AUTO_SKIP_DONE=1, default). So you can re-invoke this script after a partial run
# and it will resume where it left off.
#
# Pass-through to run_pipeline.sh:
#   SKIP_PREP=1 SKIP_ID_LP=1 bash run_all_datasets.sh   # forwarded to each pipeline run
#
# Override pipeline knobs (forwarded):
#   FEWSHOT_RATIOS="0.05 0.10 0.20" FEWSHOT_EPOCHS=80 bash run_all_datasets.sh

set -uo pipefail   # do NOT use -e: we want to continue on per-dataset failures

ROOT=${ROOT:-/data/hwu/workspace/Moirai2}
TIANHAO_ROOT=${TIANHAO_ROOT:-/data/hwu/tianhao_data}
# PATTERN '*' picks up every entry; archives, non-dirs, system dirs (__MACOSX),
# and dirs without subject layout are filtered out below by content sanity checks.
PATTERN=${PATTERN:-*}
REGEN_CONFIG=${REGEN_CONFIG:-1}
STOP_ON_ERROR=${STOP_ON_ERROR:-0}
NUM_EPOCHS=${NUM_EPOCHS:-100}
# Split percentages per task — forwarded to make_configs.py and run_pipeline.sh
LP_SPLIT_PCT=${LP_SPLIT_PCT:-90}
FFT_SPLIT_PCT=${FFT_SPLIT_PCT:-85}
export LP_SPLIT_PCT FFT_SPLIT_PCT
# Where to put per-dataset prep outputs.
#   "src"       : <src_dir>/$PREP_SUBDIR/        (colocate with raw data, default)
#   "workspace" : $ROOT/data_processed/<name>/   (old behaviour)
DATA_OUT_MODE=${DATA_OUT_MODE:-src}
PREP_SUBDIR=${PREP_SUBDIR:-moirai2_prep}

# DRY_RUN=1 → smoke test every dataset end-to-end (all 7 pipeline stages)
# but each training/adaptation stage runs only 1 epoch / 2 batches, and OOD
# scripts evaluate only the first OOD subject. Results land under
# results_moirai2/_dryrun/<name>/ to avoid overwriting real runs.
DRY_RUN=${DRY_RUN:-0}
if [[ "$DRY_RUN" == "1" ]]; then
    NUM_EPOCHS=1
    REGEN_CONFIG=1
    FORCE=1   # don't reuse cached stage outputs from real runs
    export DRY_RUN FORCE
    echo "[DRY RUN] NUM_EPOCHS=1, REGEN_CONFIG=1, FORCE=1"
    echo "[DRY RUN] results -> \$ROOT/results_moirai2/_dryrun/<name>/"
fi

cd "$ROOT"

shopt -s nullglob
SRC_DIRS=("$TIANHAO_ROOT"/$PATTERN)
shopt -u nullglob

if [[ ${#SRC_DIRS[@]} -eq 0 ]]; then
    echo "No directories matching $TIANHAO_ROOT/$PATTERN — nothing to do."
    exit 0
fi

echo "Found ${#SRC_DIRS[@]} dataset(s):"
for d in "${SRC_DIRS[@]}"; do echo "  - $d"; done
echo

declare -a OK_LIST FAIL_LIST

for src_dir in "${SRC_DIRS[@]}"; do
    raw_name=$(basename "$src_dir")

    # 1) Skip compressed archives
    case "$raw_name" in
        *.tar.gz|*.tgz|*.tar|*.gz|*.zip|*.tar.bz2|*.tar.xz|*.7z|*.rar)
            echo "[skip] archive: $raw_name"
            continue ;;
    esac

    # 2) Skip system / hidden / metadata directories
    case "$raw_name" in
        __MACOSX|.*|\$RECYCLE.BIN|System\ Volume\ Information)
            echo "[skip] system/hidden dir: $raw_name"
            continue ;;
    esac

    # 3) Must be a directory (skips loose files like extract_unpacked.sh)
    if [[ ! -d "$src_dir" ]]; then
        echo "[skip] not a directory: $raw_name"
        continue
    fi

    # 4) Sanity: must contain a subject-like layout. Broader than before so we don't
    #    miss datasets with non-standard naming (mimic-style, posture-style, etc.).
    shopt -s nullglob
    _emg_files=(
        "$src_dir"/*/train_emg.npy
        "$src_dir"/*/X_train.npy
        "$src_dir"/*/train_emg_*.npy
        "$src_dir"/*/X_train_*.npy
        "$src_dir"/*/train_PPGs_*.npy
    )
    shopt -u nullglob
    if [[ ${#_emg_files[@]} -eq 0 ]]; then
        echo "[skip] no subject-like dirs in $raw_name (no */{train_emg,X_train,train_PPGs}*.npy)"
        continue
    fi

    # Short name: strip trailing _processed (case-insensitive) and lowercase
    name=$(echo "$raw_name" | sed -E 's/_[Pp][Rr][Oo][Cc][Ee][Ss][Ss][Ee][Dd]$//' | tr '[:upper:]' '[:lower:]')

    if [[ "$DATA_OUT_MODE" == "src" ]]; then
        DATA_OUT="$src_dir/$PREP_SUBDIR"
    else
        DATA_OUT="$ROOT/data_processed/$name"
    fi
    RES="$ROOT/results_moirai2/$name"
    [[ "$DRY_RUN" == "1" ]] && RES="$ROOT/results_moirai2/_dryrun/$name"
    LP_CFG="$ROOT/config_${name}_lp.yaml"
    FFT_CFG="$ROOT/config_${name}_fft.yaml"

    echo
    echo "##########################################################"
    echo "# Dataset: $name"
    echo "#   Source : $src_dir"
    echo "#   Data   : $DATA_OUT"
    echo "#   Results: $RES"
    echo "##########################################################"

    # Generate configs (unless they already exist and REGEN_CONFIG=0)
    if [[ "$REGEN_CONFIG" == "1" || ! -f "$LP_CFG" || ! -f "$FFT_CFG" ]]; then
        echo "[$(date '+%H:%M:%S')] Generating configs for $name"
        python make_configs.py \
            --src_root  "$src_dir" \
            --name      "$name" \
            --data_out  "$DATA_OUT" \
            --res_root  "$RES" \
            --num_epochs "$NUM_EPOCHS" \
            --lp_split_pct  "$LP_SPLIT_PCT" \
            --fft_split_pct "$FFT_SPLIT_PCT" \
            --out_dir   "$ROOT"
        if [[ $? -ne 0 ]]; then
            echo "[FAIL] config generation failed for $name"
            FAIL_LIST+=("$name (config)")
            [[ "$STOP_ON_ERROR" == "1" ]] && exit 1 || continue
        fi
    else
        echo "Reusing existing configs:"
        echo "  $LP_CFG"
        echo "  $FFT_CFG"
    fi

    # Run pipeline for this dataset
    DATASET="$name" \
    SRC_ROOT="$src_dir" \
    DATA_OUT="$DATA_OUT" \
    RES="$RES" \
    LP_CONFIG="$LP_CFG" \
    FFT_CONFIG="$FFT_CFG" \
        bash run_pipeline.sh

    rc=$?
    if [[ $rc -eq 0 ]]; then
        echo "[OK] $name finished"
        OK_LIST+=("$name")
    else
        echo "[FAIL] $name pipeline exited with $rc"
        FAIL_LIST+=("$name (pipeline rc=$rc)")
        [[ "$STOP_ON_ERROR" == "1" ]] && exit 1
    fi
done

echo
echo "##########################################################"
echo "# Summary"
echo "##########################################################"
echo "OK   (${#OK_LIST[@]}):"
for n in "${OK_LIST[@]}"; do echo "  - $n"; done
echo "FAIL (${#FAIL_LIST[@]}):"
for n in "${FAIL_LIST[@]}"; do echo "  - $n"; done

[[ ${#FAIL_LIST[@]} -eq 0 ]] && exit 0 || exit 2
