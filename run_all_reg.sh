#!/bin/bash

DATASETS=(
  # mimic_spo2
  # mimic_glucose
  # mimic_lactate
  # mimic_potassium
  # mimic_resp
  # mimic_sodium
  # mimic_spo2
  # mimic_temp
  # mimic_troponin
  # wesad/0
  DALIA
  # ppg_bp_diastolic
  # ppg_bp_systolic
  # auscultatory_diastolic
  # auscultatory_systolic
  # oscillometric_diastolic
  # oscillometric_systolic
  # ucsf_A1C
)

for dataset in "${DATASETS[@]}"; do
  echo "========== Training on: $dataset =========="
  python moirai2_trainer.py --config_path config_reg.yaml --dataset "$dataset"
  echo "========== Finished: $dataset =========="
  echo ""
done