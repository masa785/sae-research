#!/bin/bash
# スケール × 非線形性の交互作用: h_dim=8 × 1-R^2 {0, 10.5, 28.1}% × 両手法 × 10 seeds = 60 runs。
#
# h_dim=3 で得た「動作範囲 10.5% -> 42.7%(約4倍)」が次元を上げても保たれるかを見る。
# 非線形度は h_dim=3 と同じ 1-R^2 水準に揃えてある(config 側で slope を逆算済み)。
#
# 1 ジョブあたり OMP_NUM_THREADS=1 に絞って 6 並列で流す。torch の既定 4 スレッドでも
# 実効は 0.85 コア程度しか使わないので、並列度を上げた方が全体は速い。
#
#   ./run_h8_nonlinear.sh            # 全 60 本
#   PARALLEL=4 ./run_h8_nonlinear.sh # 並列度を変える

set -u
cd "$(dirname "$0")"
PY=../.venv/bin/python
PARALLEL=${PARALLEL:-6}
SEEDS=$(seq 44 53)

for level in 00 10 28; do
  for seed in $SEEDS; do
    echo "ours $level $seed"
    echo "song $level $seed"
  done
done | xargs -P "$PARALLEL" -L 1 bash -c '
  set -- $0 $@
  method=$1; level=$2; seed=$3
  cfg=configs/pmd_h8_nl${level}.yaml
  if [ "$method" = "ours" ]; then
    OMP_NUM_THREADS=1 '"$PY"' train.py --config "$cfg" --seed "$seed" \
      --wandb-mode disabled --tag "ours_h8nl${level}_s${seed}" > /dev/null 2>&1
  else
    OMP_NUM_THREADS=1 '"$PY"' baseline_song.py --config "$cfg" --seed "$seed" \
      --tag "song_h8nl${level}_s${seed}" > /dev/null 2>&1
  fi
  echo "[done] $method nl$level s$seed (rc=$?)"
'
echo "=== 全 60 本が終了 ==="
