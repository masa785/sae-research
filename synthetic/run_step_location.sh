#!/bin/bash
# 段差の位置の特定(2026-09-09): h_dim = 6, 7 × 10 seeds + h_dim=7 の num_domains 対照 = 30 runs。
#
# 2026-09-09 にエッジ単位 F1 で検定し直したところ、劣化は次元に対する傾きではなく**段差**だと
# 判明した(h_dim=3 の F1 0.938 対 h_dim=5 の 0.948 で p=0.3884 = 差なし、h_dim=5 対 h_dim=8 の
# 0.719 で p=0.0001)。h_dim=5 と 8 の間が空いているので 6 と 7 を埋めて位置を挟み込む。
#
# 3 条件:
#   pmd_h6_nl28        h_dim=6, num_domains=8   (余裕 8/7 = 1.14)
#   pmd_h7_nl28        h_dim=7, num_domains=8   (余裕 8/8 = 1.00 = 境界)
#   pmd_h7_nl28_dom12  h_dim=7, num_domains=12  (余裕 12/8 = 1.50。h7 との差は num_domains のみ)
#
# 3 つ目は、同一次元で num_domains だけを振る対照。2026-09-09 に「SV 条件の余裕は犯人ではない」
# (h_dim=5 と 8 が同じ余裕 1.33 で F1 が 0.948 対 0.719)と次元をまたいで推論したが、
# これを同一次元内で直接検定する。あわせて h_dim=7 が余裕ちょうど 1.00 の境界にある点も潰す。
#
# hidden_dim は 3 条件とも 64 の既定値のまま(h_dim=3/5/8 と揃え、容量の寄与を分離する)。
# 非線形度は 1-R^2 = 28.07% に揃えてある(config 側で slope を逆算済み)。
#
# 1 ジョブあたり OMP_NUM_THREADS=1 に絞って流す。**既定の並列度は 3**: h_dim=6/7 は
# h_dim=3 系より 1 プロセスあたりのメモリを食うため、6 並列だと OS にジョブごと落とされた
# (2026-09-09、h6 の 10 本と h7 の 2 本を終えた時点で kill)。
#
# **完了済みの run はスキップする**ので、途中で落ちてもそのまま再実行すれば続きから走る。
#
#   ./run_step_location.sh            # 未完了ぶんだけ
#   PARALLEL=6 ./run_step_location.sh # 並列度を上げる(メモリに余裕があるとき)
#   FORCE=1 ./run_step_location.sh    # スキップせず全部引き直す

set -u
cd "$(dirname "$0")"
PY=../.venv/bin/python
PARALLEL=${PARALLEL:-3}
FORCE=${FORCE:-0}
SEEDS=$(seq 44 53)

for cfg in h6_nl28 h7_nl28 h7_nl28_dom12; do
  for seed in $SEEDS; do
    # 同名タグの完了済み run(metrics.json まで書けているもの)があれば飛ばす
    if [ "$FORCE" = "0" ] && \
       compgen -G "../results/synthetic/*ours_${cfg}_s${seed}/metrics.json" > /dev/null; then
      echo "[skip] $cfg s$seed" >&2
      continue
    fi
    echo "$cfg $seed"
  done
done | xargs -P "$PARALLEL" -L 1 bash -c '
  set -- $0 $@
  cfg=$1; seed=$2
  OMP_NUM_THREADS=1 '"$PY"' train.py --config "configs/pmd_${cfg}.yaml" --seed "$seed" \
    --wandb-mode disabled --tag "ours_${cfg}_s${seed}" > /dev/null 2>&1
  echo "[done] $cfg s$seed (rc=$?)"
'
echo "=== 終了 ==="
