#!/bin/bash
# A2 の革新性の罰則が同定を壊さないかの検証(2026-09-29): h_dim=5 × innovation {1, 10} × 10 seeds。
#
# 実データでは GCL が退化解(エンコーダが u を h に書き込み、eps_t が h_{t-1} と相関する)に落ちた。
# 塞ぐ候補が eps_t と h_{t-1} の相関への罰則(gcl_sae/losses.py innovation_penalty)。真の解では
# 母集団上ゼロなので同定を歪めないはずだが、有限バッチ・学習経路上で害が無いかを真値で確かめる。
#
# 比較対象は 2026-09-05 の ours_h5nl28(pmd_h5_nl28、seeds 44-53)を**再計算せずに使う**。
# 罰則を足しても係数 0 なら計算経路は同一のはずなので、それを seed 44 の引き直し
# (ours_h5nl28_repro_s44)で確かめる。metrics が完全一致しなければ基準を全部引き直すこと。
#
#   ./run_innovation.sh            # 未完了ぶんだけ
#   PARALLEL=6 ./run_innovation.sh
#   FORCE=1 ./run_innovation.sh

set -u
cd "$(dirname "$0")"
PY=../.venv/bin/python
PARALLEL=${PARALLEL:-3}
FORCE=${FORCE:-0}

{
  echo "pmd_h5_nl28 ours_h5nl28_repro 44"
  for seed in $(seq 44 53); do
    echo "pmd_h5_nl28_innov1 ours_h5nl28_innov1 $seed"
    echo "pmd_h5_nl28_innov10 ours_h5nl28_innov10 $seed"
  done
} | while read -r cfg tag seed; do
  if [ "$FORCE" = "0" ] && \
     compgen -G "../results/synthetic/*${tag}_s${seed}/metrics.json" > /dev/null; then
    echo "[skip] $tag s$seed" >&2
    continue
  fi
  echo "$cfg $tag $seed"
done | xargs -P "$PARALLEL" -L 1 bash -c '
  set -- $0 $@
  cfg=$1; tag=$2; seed=$3
  OMP_NUM_THREADS=1 '"$PY"' train.py --config "configs/${cfg}.yaml" --seed "$seed" \
    --wandb-mode disabled --tag "${tag}_s${seed}" > /dev/null 2>&1
  echo "[done] $tag s$seed (rc=$?)"
'
echo "=== 終了 ==="
