#!/bin/bash
# Portable Python wrapper for Stage 2 FlowEdit + 2x Zoom SR with Observation-Gated Split.
#
# Usage: set `"python": "scripts/run_sr_with_obs_gate.sh"` in your Stage 2 controller config
# (and export SKYFALL_PYTHON / SKYFALL_SOURCE_PATH if non-default).
#
# Behavior:
#   - Enables MEM_VISIBLE_SUBSET=1 for visible-subset rendering & chunked appearance MLP.
#   - For SR training runs (`train.py ... --idu_sr_zoom 2`), precomputes `gate_full.pt` once
#     using `scripts/precompute_obs_gate.py`, then enables observation-gated screen splitting.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${SKYFALL_PYTHON:-python3}"

export MEM_VISIBLE_SUBSET="${MEM_VISIBLE_SUBSET:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ "${1:-}" == "-u" && "${2:-}" == */train.py && " $* " == *" --idu_sr_zoom 2 "* ]]; then
  SUP=$(echo " $* " | sed -n 's/.* --idu_sr_supervision \([^ ]*\) .*/\1/p')
  SRC="${SKYFALL_SOURCE_PATH:-$(echo " $* " | sed -n 's/.* -s \([^ ]*\) .*/\1/p')}"
  if [[ -z "${SRC}" ]]; then
    SRC=$(echo " $* " | sed -n 's/.* --source_path \([^ ]*\) .*/\1/p')
  fi
  [ -s "${SUP}" ] || { echo "[obs-gate] cannot find --idu_sr_supervision in args" >&2; exit 96; }
  [ -n "${SRC}" ] || { echo "[obs-gate] cannot determine scene --source_path / SKYFALL_SOURCE_PATH" >&2; exit 96; }

  GATE_DIR="$(dirname "${SUP}")/gate"
  mkdir -p "${GATE_DIR}"
  if [ ! -s "${GATE_DIR}/gate_full.pt" ]; then
    (cd "${REPO_ROOT}" && "${PY}" -u "${REPO_ROOT}/scripts/precompute_obs_gate.py" \
      --supervision "${SUP}" --source-path "${SRC}" --out "${GATE_DIR}/gate_full.pt") >&2
  fi

  export DENS_MAXGRAD_FRAC="${DENS_MAXGRAD_FRAC:-0.01}"
  export DENS_SCREEN_SPLIT_PX="${DENS_SCREEN_SPLIT_PX:-8}"
  export DENS_GATE_FILE="${GATE_DIR}/gate_full.pt"
  export DENS_GATE_OBS_K="${DENS_GATE_OBS_K:-12}"
  export DENS_GATE_TOL="${DENS_GATE_TOL:-0.5}"
  export DENS_GATE_SPLIT_ONLY="${DENS_GATE_SPLIT_ONLY:-1}"
  export DENS_MAX_POINTS="${DENS_MAX_POINTS:-14000000}"
  export MEM_LOG_EVERY="${MEM_LOG_EVERY:-200}"
fi

exec "${PY}" "$@"
