#!/bin/bash
# 負例修正の機序: 誤ラベル率 0.0 / 0.03 / 0.06 / 0.125 / 0.25 / 0.50 × 10 seeds = 60 runs。
# 0.125 が素の randperm(num_domains=8)に相当。性能が誤ラベル率に対して単調に悪化するなら、
# 負例修正は「たまたま効いた」ではなく設計として説明できる。
#
# 併せて公平性チェック 10 runs: Song の B_sparsity を公式既定の 1e-8 から本手法と同じ
# 1e-3 に揃えて線形条件で回す。構造復元の差がハイパラ由来でないことを確かめるため。
set -u
cd "$(dirname "$0")"
PY=../.venv/bin/python
PARALLEL=${PARALLEL:-6}
{
  for r in 000 003 006 0125 025 050; do
    for seed in $(seq 44 53); do echo "mis $r $seed"; done
  done
  for seed in $(seq 44 53); do echo "songbsp 10 $seed"; done
} | xargs -P "$PARALLEL" -L 1 bash -c '
  set -- $0 $@
  kind=$1; arg=$2; seed=$3
  if [ "$kind" = "mis" ]; then
    OMP_NUM_THREADS=1 '"$PY"' train.py --config "configs/pmd_mis${arg}.yaml" --seed "$seed" \
      --wandb-mode disabled --tag "ours_mis${arg}_s${seed}" > /dev/null 2>&1
  else
    OMP_NUM_THREADS=1 '"$PY"' baseline_song.py --config "configs/pmd_mlp${arg}.yaml" --seed "$seed" \
      --b-sparsity 1e-3 --tag "songbsp_mlp${arg}_s${seed}" > /dev/null 2>&1
  fi
  echo "[done] $kind $arg s$seed (rc=$?)"
'
echo "=== 全 70 本が終了 ==="
