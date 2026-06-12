#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-runs/reproduce_${TS}}"
SEED="${SEED:-20260519}"
BUDGET_RATIO="${BUDGET_RATIO:-100}"
START_PERIOD="${START_PERIOD:-50}"
TEST_PERIODS="${TEST_PERIODS:-60}"
TRAIN_PERIODS="${TRAIN_PERIODS:-15}"
MAX_CONCURRENT="${MAX_CONCURRENT:-10}"
MIN_SYSTEM_FREE_GB="${MIN_SYSTEM_FREE_GB:-40}"
MAX_BACKGROUND_EVOLUTION_TASKS="${MAX_BACKGROUND_EVOLUTION_TASKS:-8}"
FLUSH_MEMORY_EVERY_N_TIMESTEPS="${FLUSH_MEMORY_EVERY_N_TIMESTEPS:-8}"
GPU_IDS="${GPU_IDS:-0}"
GAVE_DEVICE="${GAVE_DEVICE:-cpu}"
LLM_CONFIG="${LLM_CONFIG:-config/llm_configs/aliyun_qwen37_max_20260608_nothink.yaml}"
REASONINGBANK_LLM_STRICT="${REASONINGBANK_LLM_STRICT:-1}"

AGENT_MODE="${AGENT_MODE:-full}"
MEMORY_MODE="${MEMORY_MODE:-frozen}"
RETRIEVAL_K="${RETRIEVAL_K:-1}"
PROMPT_MODE="${PROMPT_MODE:-memory-first}"
MEMORY_DESIGN="${MEMORY_DESIGN:-online-bidding-rule}"
TAU_MODE="${TAU_MODE:-dynamic}"
CREDIT_MODE="${CREDIT_MODE:-trca}"
BAR_GATE_MODE="${BAR_GATE_MODE:-dynamic}"
BETA_CONTROL_MODE="${BETA_CONTROL_MODE:-spendout-clamp}"

mkdir -p "$RUN_ROOT"

if [ -f .env.local ]; then
  set -a
  . ./.env.local
  set +a
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1

if [ -n "$LLM_CONFIG" ]; then
  export REASONINGBANK_LLM_CONFIG="$LLM_CONFIG"
  export REASONINGBANK_LLM_STRICT
fi

gpu_args=()
for gpu in $GPU_IDS; do
  gpu_args+=("$gpu")
done

common_train_args=(
  --train
  --use-parquet
  --stream-traffic-by-timestep
  --max-background-evolution-tasks "$MAX_BACKGROUND_EVOLUTION_TASKS"
  --flush-memory-every-n-timesteps "$FLUSH_MEMORY_EVERY_N_TIMESTEPS"
  --agent-mode "$AGENT_MODE"
  --prompt-mode "$PROMPT_MODE"
  --memory-design "$MEMORY_DESIGN"
  --disable-auto-adapt-k
  --tau-mode "$TAU_MODE"
  --credit-mode "$CREDIT_MODE"
  --bar-gate-mode "$BAR_GATE_MODE"
  --beta-control-mode "$BETA_CONTROL_MODE"
  --budget-ratio "$BUDGET_RATIO"
  --seed "$SEED"
  --gave-device "$GAVE_DEVICE"
)

if [ "${USE_GPU:-1}" = "1" ]; then
  common_train_args+=(--use-gpu --gpu-ids "${gpu_args[@]}")
fi

check_inputs() {
  "$PYTHON" - <<'PY'
from pathlib import Path
required = [
    "main_train_concurrent.py",
    "main_train_sequential.py",
    "merge_chromadb.py",
    "compute_metrics_trajectory.py",
    "environment_MAB.yml",
]
missing = [p for p in required if not Path(p).exists()]
if missing:
    raise SystemExit(f"Missing required files: {missing}")
traffic_50 = Path("data/traffic/period-50.parquet")
if not traffic_50.exists():
    print("WARNING: data/traffic/period-50.parquet is missing; full runs require processed traffic data.")
print("Artifact sanity check passed.")
PY
}

smoke_mock() {
  local run_dir="$RUN_ROOT/smoke_mock_p50"
  mkdir -p "$run_dir"
  "$PYTHON" -u main_train_concurrent.py \
    --train \
    --periods 51 \
    --start-period 50 \
    --stop-after-timesteps "${SMOKE_TIMESTEPS:-2}" \
    --checkpoint-dir "$run_dir/checkpoints" \
    --checkpoint-save-dir "$run_dir/checkpoints" \
    --trajectory-dir "$run_dir/trajectory" \
    --max-concurrent 1 \
    --min-system-free-gb "$MIN_SYSTEM_FREE_GB" \
    --mock-llm \
    --memory-mode none \
    --retrieval-k 0 \
    --disable-self-evolution \
    "${common_train_args[@]}"
}

train_15_concurrent() {
  local run_dir="${TRAIN_RUN_DIR:-$RUN_ROOT/train15_concurrent}"
  mkdir -p "$run_dir"
  "$PYTHON" -u main_train_concurrent.py \
    --train \
    --periods "$TRAIN_PERIODS" \
    --start-period 0 \
    --checkpoint-dir "$run_dir/checkpoints" \
    --checkpoint-save-dir "$run_dir/checkpoints" \
    --trajectory-dir "$run_dir/trajectory" \
    --max-concurrent "${TRAIN_MAX_CONCURRENT:-15}" \
    --min-system-free-gb "$MIN_SYSTEM_FREE_GB" \
    --memory-mode full \
    --retrieval-k "$RETRIEVAL_K" \
    "${common_train_args[@]}"
}

train_15_sequential() {
  local run_dir="${TRAIN_RUN_DIR:-$RUN_ROOT/train15_sequential}"
  mkdir -p "$run_dir"
  "$PYTHON" -u main_train_sequential.py \
    --train \
    --periods "$TRAIN_PERIODS" \
    --start-period 0 \
    --checkpoint-dir "$run_dir/checkpoints" \
    --trajectory-dir "$run_dir/trajectory" \
    --memory-mode full \
    --retrieval-k "$RETRIEVAL_K" \
    "${common_train_args[@]}"
}

merge_memory() {
  local checkpoint_dir="${CHECKPOINT_DIR:-$RUN_ROOT/train15_concurrent/checkpoints}"
  local output_dir="${MERGED_DIR:-$checkpoint_dir/chroma_db_merged}"
  "$PYTHON" -u merge_chromadb.py \
    --checkpoint-dir "$checkpoint_dir" \
    --output-dir "$output_dir"
  echo "Merged memory bank: $output_dir"
}

test_50_59() {
  local checkpoint_dir="${CHECKPOINT_DIR:-$RUN_ROOT/train15_concurrent/checkpoints/chroma_db_merged}"
  local run_dir="${TEST_RUN_DIR:-$RUN_ROOT/test_50_59}"
  mkdir -p "$run_dir"
  "$PYTHON" -u main_train_concurrent.py \
    --train \
    --test-mode \
    --periods "$TEST_PERIODS" \
    --start-period "$START_PERIOD" \
    --checkpoint-dir "$checkpoint_dir" \
    --checkpoint-save-dir "$run_dir/checkpoints" \
    --trajectory-dir "$run_dir/trajectory" \
    --max-concurrent "$MAX_CONCURRENT" \
    --min-system-free-gb "$MIN_SYSTEM_FREE_GB" \
    --memory-mode "$MEMORY_MODE" \
    --retrieval-k "$RETRIEVAL_K" \
    --disable-self-evolution \
    "${common_train_args[@]}"
}

metrics() {
  local trajectory_dir="${TRAJECTORY_DIR:-$RUN_ROOT/test_50_59/trajectory}"
  local output_dir="${METRICS_DIR:-$RUN_ROOT/metrics}"
  "$PYTHON" -u compute_metrics_trajectory.py \
    --data-dir "$trajectory_dir" \
    --periods 50-59 \
    --output-dir "$output_dir" \
    --welfare-mode cpa-penalized
}

case "${1:-help}" in
  check)
    check_inputs
    ;;
  smoke-mock)
    check_inputs
    smoke_mock
    ;;
  train-15-concurrent)
    check_inputs
    train_15_concurrent
    ;;
  train-15-sequential)
    check_inputs
    train_15_sequential
    ;;
  merge)
    merge_memory
    ;;
  test-50-59)
    check_inputs
    test_50_59
    ;;
  metrics)
    metrics
    ;;
  all-concurrent)
    check_inputs
    train_15_concurrent
    merge_memory
    test_50_59
    metrics
    ;;
  help|--help|-h)
    cat <<'EOF'
Usage:
  bash scripts/run_reproduce_smab.sh check
  bash scripts/run_reproduce_smab.sh smoke-mock
  bash scripts/run_reproduce_smab.sh train-15-concurrent
  bash scripts/run_reproduce_smab.sh train-15-sequential
  bash scripts/run_reproduce_smab.sh merge
  bash scripts/run_reproduce_smab.sh test-50-59
  bash scripts/run_reproduce_smab.sh metrics
  bash scripts/run_reproduce_smab.sh all-concurrent

Common overrides:
  PYTHON=/path/to/python
  LLM_CONFIG=config/llm_configs/aliyun_qwen37_max_20260608_nothink.yaml
  GPU_IDS="0 1 2 3 4 5"
  RUN_ROOT=runs/reproduce_main
  CHECKPOINT_DIR=runs/reproduce_main/train15_concurrent/checkpoints/chroma_db_merged
  TRAJECTORY_DIR=runs/reproduce_main/test_50_59/trajectory
  AGENT_MODE=full
  MEMORY_MODE=frozen
  RETRIEVAL_K=1
EOF
    ;;
  *)
    echo "Unknown stage: $1" >&2
    echo "Run: bash scripts/run_reproduce_smab.sh help" >&2
    exit 2
    ;;
esac
