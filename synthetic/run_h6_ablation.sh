#!/bin/bash
# 段差(h_dim=5 → 6)の原因の切り分け(2026-10-06): h_dim=6 で 1 変数ずつ振る × 10 seeds = 30 runs。
#
#   pmd_h6_nl28_hd128   エンコーダの hidden_dim 64 → 128(容量)
#   pmd_h6_nl28_tk12    topk 6 → 12(topk = h_dim の臨界性)
#   pmd_h6_nl28_tk24    topk 6 → 24(z_dim=24 なので TopK による疎化なし)
#
# 比較対象は 2026-09-09〜12 の ours_h6_nl28(seeds 44-53)を再計算せずに使う。その後の合成側の変更は
# innovation 罰則の追加だけで、係数 0 なら計算経路が同一であることを 2026-09-29 に確認済み(seed 44 がビット一致)。
#
# h_dim=6/7 は 1 プロセスあたりのメモリが大きく 6 並列で OS に落とされた(2026-09-09)ので既定は 3 並列。
# 完了済みの run はスキップする。
#
#   ./run_h6_ablation.sh
#   PARALLEL=2 ./run_h6_ablation.sh
#   FORCE=1 ./run_h6_ablation.sh

set -u
cd "$(dirname "$0")"
PY=../.venv/bin/python
PARALLEL=${PARALLEL:-3}
FORCE=${FORCE:-0}

for cfg in hd128 tk12 tk24; do
  for seed in $(seq 44 53); do
    tag="ours_h6nl28_${cfg}"
    if [ "$FORCE" = "0" ] && \
       compgen -G "../results/synthetic/*${tag}_s${seed}/metrics.json" > /dev/null; then
      echo "[skip] $tag s$seed" >&2
      continue
    fi
    echo "$cfg $tag $seed"
  done
done | xargs -P "$PARALLEL" -L 1 bash -c '
  set -- $0 $@
  cfg=$1; tag=$2; seed=$3
  OMP_NUM_THREADS=1 '"$PY"' train.py --config "configs/pmd_h6_nl28_${cfg}.yaml" --seed "$seed" \
    --wandb-mode disabled --tag "${tag}_s${seed}" > /dev/null 2>&1
  echo "[done] $tag s$seed (rc=$?)"
'
echo "=== 終了 ==="
