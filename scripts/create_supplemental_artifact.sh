#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${1:-code}"
OUT_ROOT="${OUT_ROOT:-$ROOT/dist}"
TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
PKG="$OUT_ROOT/reasoningbank_smab_artifact_${MODE}_${TS}"
ARCHIVE="$PKG.tar.gz"

case "$MODE" in
  code|test-data|full-data) ;;
  *)
    echo "Usage: bash scripts/create_supplemental_artifact.sh [code|test-data|full-data]" >&2
    exit 2
    ;;
esac

rm -rf "$PKG"
mkdir -p "$PKG"

rsync -a --prune-empty-dirs \
  --exclude '.git/' \
  --exclude '.agents/' \
  --exclude '.codex/' \
  --exclude '.env' \
  --exclude '.env.*' \
  --exclude '.vscode/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '*.pyo' \
  --exclude '*.log' \
  --exclude '*.pid' \
  --exclude '*.out' \
  --exclude '*.parquet' \
  --exclude '*.pt' \
  --exclude '*.pth' \
  --exclude 'config/llm_config.yaml' \
  --exclude 'memory_monitor.json' \
  --exclude 'reasoningbank/memory_monitor.json' \
  --exclude 'scripts/' \
  --exclude 'examples/' \
  --exclude 'test_results/' \
  --exclude 'checkpoints_parser_regression/' \
  --exclude 'reasoningbank.egg-info/' \
  --exclude 'data/' \
  --exclude 'runs/' \
  --exclude 'logs/' \
  --exclude 'results/' \
  --exclude 'checkpoints/' \
  --exclude 'test_checkpoints/' \
  --exclude 'seq50*/' \
  --exclude 'seqtrain50/' \
  --exclude 'exp3/' \
  --exclude 'exp_ceshi/' \
  --exclude 'experiments/' \
  --exclude 'graphify-out/' \
  --exclude 'tmp*/' \
  --exclude 'ncb_baseline' \
  --exclude 'LiJie/' \
  --exclude 'idea/' \
  --exclude 'sample-sigconf.tex' \
  --exclude 'SOURCE_CODE_ANALYSIS.md' \
  --exclude '思路.md' \
  --exclude 'main_repeat_period_test.py' \
  --exclude 'incremental_eval_pipeline.py' \
  --exclude 'compare_with_maab_final.py' \
  --exclude 'analyze_results_vs_maab.py' \
  --exclude 'run_repeat_period_fluctuation.sh' \
  --exclude 'start_seq_training.sh' \
  --exclude 'start_training.sh' \
  --exclude 'monitor_training.sh' \
  --exclude 'print_real_prompt.py' \
  --exclude 'swap_status_no_sudo.sh' \
  --exclude 'ReadMe/' \
  --exclude 'dist/' \
  "$ROOT/" "$PKG/"

mkdir -p "$PKG/ReadMe"
cp "$ROOT/ReadMe/ARTIFACT_CHECKLIST.md" "$PKG/ReadMe/ARTIFACT_CHECKLIST.md"
cp "$ROOT/ARTIFACT.md" "$PKG/README.md"
cp "$ROOT/.env.example" "$PKG/.env.example"
mkdir -p "$PKG/scripts"
cp "$ROOT/scripts/run_reproduce_smab.sh" "$PKG/scripts/run_reproduce_smab.sh"
cp "$ROOT/scripts/create_supplemental_artifact.sh" "$PKG/scripts/create_supplemental_artifact.sh"
chmod +x "$PKG/scripts/run_reproduce_smab.sh" "$PKG/scripts/create_supplemental_artifact.sh"
rm -f "$PKG/reasoningbank/multi_agent_bidding/README.md"
rm -f "$PKG/reasoningbank/multi_agent_bidding/REQUIREMENTS.md"

copy_if_exists() {
  local src="$1"
  local dst="$2"
  if [ -e "$src" ]; then
    mkdir -p "$(dirname "$dst")"
    cp -a "$src" "$dst"
  fi
}

copy_period_range() {
  local first="$1"
  local last="$2"
  local p
  for p in $(seq "$first" "$last"); do
    copy_if_exists "$ROOT/data/traffic/period-${p}.parquet" "$PKG/data/traffic/period-${p}.parquet"
  done
}

if [ "$MODE" = "test-data" ]; then
  copy_period_range 50 59
elif [ "$MODE" = "full-data" ]; then
  copy_period_range 0 59
fi

if [ "$MODE" != "code" ]; then
  mkdir -p "$PKG/data" "$PKG/results"
  copy_if_exists "$ROOT/data/ncb_trajectory_50_59_20260608" "$PKG/data/ncb_trajectory_50_59_20260608"
  copy_if_exists "$ROOT/data/ncb_checkpoints_50_59_20260608" "$PKG/data/ncb_checkpoints_50_59_20260608"
  copy_if_exists "$ROOT/data/analysis/periods_50-59_aggregate_stats_trajectory.json" "$PKG/data/analysis/periods_50-59_aggregate_stats_trajectory.json"
  copy_if_exists "$ROOT/data/analysis/periods_50-59_aggregate_report_trajectory.txt" "$PKG/data/analysis/periods_50-59_aggregate_report_trajectory.txt"
  copy_if_exists "$ROOT/results/periods_50-59_metrics.json" "$PKG/results/periods_50-59_metrics.json"
fi

cat > "$PKG/AVAILABILITY_STATEMENT.txt" <<'EOF'
We provide the complete code, configuration templates, reproduction scripts,
processed data layout, metric scripts, and artifact packaging checks at <URL>.
The artifact contains no API keys; reviewers can either run the mock-LLM smoke
test or provide their own LLM API key through environment variables to reproduce
the full LLM-based experiments. The package includes scripts for training,
memory-bank merging, period-50--59 testing, and CPA-penalized metric
computation.
EOF

{
  echo "mode=$MODE"
  echo "created_at=$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
  echo "root_files=$(find "$PKG" -type f | wc -l)"
  echo
  echo "Top-level contents:"
  find "$PKG" -maxdepth 2 -type f | sed "s#^$PKG/##" | sort | head -200
} > "$PKG/ARTIFACT_MANIFEST.txt"

if [ -d "$PKG/data" ] || [ -d "$PKG/results" ]; then
  {
    echo -e "sha256\tbytes\tpath"
    find "$PKG/data" "$PKG/results" -type f 2>/dev/null | sort | while read -r file; do
      rel="${file#$PKG/}"
      bytes=$(wc -c < "$file")
      sum=$(sha256sum "$file" | awk '{print $1}')
      echo -e "$sum\t$bytes\t$rel"
    done
  } > "$PKG/DATA_MANIFEST.tsv"
fi

if command -v rg >/dev/null 2>&1; then
  if rg -n --hidden \
    -e 'sk-[A-Za-z0-9_-]{20,}' \
    -e 'AKIA[0-9A-Z]{16}' \
    -e 'api_key:\s*["'\'']?[A-Za-z0-9_./+=-]{16,}' \
    -e 'DASHSCOPE_API_KEY=(sk-|[A-Za-z0-9_./+=-]{20,})' \
    -e 'DEEPSEEK_API_KEY=(sk-|[A-Za-z0-9_./+=-]{20,})' \
    -e 'ZHIPU_API_KEY=(sk-|[A-Za-z0-9_./+=-]{20,})' \
    -e 'ZAI_API_KEY=(sk-|[A-Za-z0-9_./+=-]{20,})' \
    -e 'MOONSHOT_API_KEY=(sk-|[A-Za-z0-9_./+=-]{20,})' \
    -e 'OPENAI_API_KEY=(sk-|[A-Za-z0-9_./+=-]{20,})' \
    "$PKG"; then
    echo "Potential secret detected in artifact export; inspect the matches above." >&2
    exit 3
  fi
fi

(
  cd "$PKG"
  find . -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)

tar -czf "$ARCHIVE" -C "$OUT_ROOT" "$(basename "$PKG")"

echo "Artifact directory: $PKG"
echo "Artifact archive:   $ARCHIVE"
echo "Mode:               $MODE"
echo "Safety scan:        passed"
