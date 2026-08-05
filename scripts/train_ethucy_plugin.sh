#!/usr/bin/env bash

set -euo pipefail

SPLITS=(eth hotel univ13 zara1 zara2)

# Prefix of the per-split model_name.
# Baseline example: MODEL_PREFIX=re_plugin
# Ours example:     MODEL_PREFIX=re_plugin_mode_social
MODEL_PREFIX="${MODEL_PREFIX:-re_plugin}"

# Root folder that stores the pretrained Resonance backbone folders:
#   ./weights/reeth
#   ./weights/rehotel
#   ./weights/reuniv13
#   ./weights/rezara1
#   ./weights/rezara2
WEIGHTS_ROOT="${WEIGHTS_ROOT:-./weights}"

# Save root for newly trained plugin logs.
SAVE_BASE_DIR="${SAVE_BASE_DIR:-./logs}"

# Python executable and main entry.
PYTHON_BIN="${PYTHON_BIN:-python}"
MAIN_PY="${MAIN_PY:-main.py}"

# Extra args can be appended from the shell, for example:
# EXTRA_ARGS="--use_mode_conditioned_social 1"
EXTRA_ARGS="${EXTRA_ARGS:-}"

for SPLIT in "${SPLITS[@]}"; do
  BACKBONE_DIR="${WEIGHTS_ROOT}/re${SPLIT}"
  MODEL_NAME="${MODEL_PREFIX}_${SPLIT}"

  echo "============================================================"
  echo "Training split: ${SPLIT}"
  echo "Backbone dir:   ${BACKBONE_DIR}"
  echo "Model name:     ${MODEL_NAME}"
  echo "Extra args:     ${EXTRA_ARGS:-<none>}"
  echo "============================================================"

  ${PYTHON_BIN} "${MAIN_PY}" \
    --model re \
    --split "${SPLIT}" \
    --model_name "${MODEL_NAME}" \
    --save_base_dir "${SAVE_BASE_DIR}" \
    --restore_args "${BACKBONE_DIR}" \
    --restore "${BACKBONE_DIR}" \
    --load_part 1 \
    --use_two_stage_plugin 1 \
    --freeze_backbone 1 \
    --plugin_detach_backbone 1 \
    ${EXTRA_ARGS}
done

