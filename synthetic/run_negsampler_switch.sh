#!/bin/bash
# A1(b): 理論と整合する負例サンプラー(素の randperm)で主結果を回し直す。90 runs。
#
# 2026-08-04 に、GCL の負例は周辺分布 p(u) から引く必要があり、v4 の同ドメイン除外は
# 積分布から log(K/(K-1)) だけずれることが判明した。既存の主結果はすべて除外ありなので、
# **コードと報告値を一致させるために回し直して、主張が変わらないかを確認する**。
#
# Song 側は GCL を使わないのでこのパラメータの影響を受けない。よって本手法のみ。
#
# **1 水準 = 10 seeds を 1 単位として回す**(結果を見てから次に進むため)。
#   ./run_negsampler_switch.sh          # 既定 mlp03(1-R^2 28.07%、分離が最大)
#   ./run_negsampler_switch.sh mlp02    # 42.68%(動作範囲の境界)
#   ./run_negsampler_switch.sh h8_nl28  # h_dim=8 側
# 判断に効く順は mlp03 -> mlp02 -> h8_nl28。主張は「動作範囲の上限」と「分離の大きさ」なので、
# その 2 点が動かなければ切り替えても結論は変わらない。
set -u
cd "$(dirname "$0")"
PY=../.venv/bin/python
PARALLEL=${PARALLEL:-6}
LEVEL=${1:-mlp03}
for seed in $(seq 44 53); do echo "pmd_${LEVEL}_nn ours_${LEVEL}nn $seed"; done \
  | xargs -P "$PARALLEL" -L 1 bash -c '
  set -- $0 $@
  OMP_NUM_THREADS=1 '"$PY"' train.py --config "configs/$1.yaml" --seed "$3" \
    --wandb-mode disabled --tag "$2_s$3" > /dev/null 2>&1
  echo "[done] $2 s$3 (rc=$?)"
'
echo "=== 終了: $LEVEL(10 seeds)==="
