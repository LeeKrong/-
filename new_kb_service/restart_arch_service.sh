#!/bin/bash
set -e

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
CONDA_BASE="${CONDA_BASE:-/home/user/anaconda3}"
ARCH_CONDA_ENV="${ARCH_CONDA_ENV:-base}"
API_PORT="${ARCH_KNOWLEDGE_API_PORT:-8909}"
LOG_FILE="${LOG_FILE:-$BASE_DIR/arch_api.log}"

if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "$ARCH_CONDA_ENV"
else
  echo "未找到 conda.sh: $CONDA_BASE/etc/profile.d/conda.sh"
  exit 1
fi

cd "$BASE_DIR"

pkill -f architecture_knowledge_api.py || true
sleep 1

nohup python architecture_knowledge_api.py > "$LOG_FILE" 2>&1 &

echo "Architecture Knowledge API 已后台启动"
echo "端口: $API_PORT"
echo "日志: $LOG_FILE"
