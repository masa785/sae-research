#!/bin/bash
# 負例サンプリングの機序を決着させる 32 runs。
#
# 誤ラベル率スイープ(2026-08-02)で、**同じ誤ラベル率 12.5% で結果が正反対**になった:
#   素の randperm(除外なし)      B+M 0.521 ± 0.142 / SHD=0 9-of-10  ← 最良
#   除外あり(誤ラベル率 0.0)      B+M 0.671 ± 0.489 / SHD=0 7-of-10
#   除外後に 12.5% 混入            B+M 0.776 ± 0.596 / SHD=0 6-of-10  ← 最悪
# つまり効いているのは誤ラベル率ではなく**負例の分布そのもの**。
# GCL は正例 p(eps,u) と負例 p(eps)p(u) を判別するもので、randperm は u を eps と独立に
# 周辺分布から引くのでちょうど p(eps)p(u) になる。同ドメイン除外は p(u'|u'!=u) から引くため
# 積分布ではなくなり、最適 logit が別物になる。randperm で偶然生じる同ドメインペアは
# 誤りではなく積分布が要求するもので、v4 の「負例修正」は概念的な誤りだった可能性が高い。
#
# ただし既存の negnaive ランは 100k steps で、比較対象の mis000 は 50k なので交絡がある。
# **50k で揃えた 10 seeds** を取れば決着する。これが最優先。
#
# 優先順に流す: negnaive(50k) -> mis025 の欠け -> mis050 -> Song の公平性チェック。
set -u
cd "$(dirname "$0")"
PY=../.venv/bin/python
PARALLEL=${PARALLEL:-6}
{
  # ① 最優先: 除外なしを 50k で 10 seeds(ステップ数の交絡を外した比較)
  for seed in $(seq 44 53); do echo "cfg pmd_negnaive ours_negnaive50k $seed"; done
  # ② 停止したスイープの残り
  for seed in 52 53; do echo "cfg pmd_mis025 ours_mis025 $seed"; done
  for seed in $(seq 44 53); do echo "cfg pmd_mis050 ours_mis050 $seed"; done
  # ③ Song の B_sparsity を本手法と揃えた公平性チェック(構造の差がハイパラ由来か)
  for seed in $(seq 44 53); do echo "songbsp pmd_mlp10 songbsp_mlp10 $seed"; done
} | xargs -P "$PARALLEL" -L 1 bash -c '
  set -- $0 $@
  kind=$1; cfg=$2; tag=$3; seed=$4
  if [ "$kind" = "cfg" ]; then
    OMP_NUM_THREADS=1 '"$PY"' train.py --config "configs/${cfg}.yaml" --seed "$seed" \
      --wandb-mode disabled --tag "${tag}_s${seed}" > /dev/null 2>&1
  else
    OMP_NUM_THREADS=1 '"$PY"' baseline_song.py --config "configs/${cfg}.yaml" --seed "$seed" \
      --b-sparsity 1e-3 --tag "${tag}_s${seed}" > /dev/null 2>&1
  fi
  echo "[done] $tag s$seed (rc=$?)"
'
echo "=== 全 32 本が終了 ==="
