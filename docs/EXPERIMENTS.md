# 実験マニフェスト(主張 → 実験 → 結果)

`synthetic/experiments.yaml` を `reproduce.py --manifest` で検証して生成。
指標は MCC ベース置換補正後(`metrics_reeval.json` があればそれ)。
DoD は次元正規化版(MCC ≥ 0.9 / SHD ÷ 真のエッジ数 ≤ 0.1)。

## standard

**主張**: 標準プロトコル(tanh 混合・a8_fixed・比 4・50k)で MCC 0.9934、10 seeds 中 7 本が構造を完全復元(SHD=0)

一次記録: RESEARCH_LOG 2026-07-28 / 2026-08-04、results.html#protocol

| 条件 | config | seeds | n | MCC | B+M | SHD 中央値 | SHD=0 | DoD(MCC / SHD) |
|---|---|---|---|---|---|---|---|---|
| GCL-SAE 標準 | `paper_min_delta.yaml` | 44–53 | 10 | 0.9934 ± 0.0096 | 0.671 | 0.0 | 7/10 | 10/10 · 7/10 |

- 図表: Figure 3 形式の定性図(tanh 混合。10 seeds の中央値 = s44) — `make_paper_figure.py '../results/synthetic/*a8fixed50k_s44' --out-dir ../results/figures`

## nonlinearity_main

**主張**: 可逆 MLP 混合で、動作範囲(MCC≥0.9 を 10 seeds 中 9 以上)は Song の 1−R²≈10.5% に対し本手法 42.7% と約 4 倍。分離が最大なのは 28.07%(10/10 対 2/10)

一次記録: RESEARCH_LOG 2026-07-31 / 2026-08-04、results.html#mlp

| 条件 | config | seeds | n | MCC | B+M | SHD 中央値 | SHD=0 | DoD(MCC / SHD) |
|---|---|---|---|---|---|---|---|---|
| ours(6 水準) | `pmd_mlp01.yaml` | 44–53 | 10 | 0.7392 ± 0.1544 | 1.544 | 3.0 | 1/10 | 1/10 · 1/10 |
| ours(6 水準) | `pmd_mlp02.yaml` | 44–53 | 10 | 0.9542 ± 0.0437 | 0.771 | 1.0 | 3/10 | 9/10 · 3/10 |
| ours(6 水準) | `pmd_mlp03.yaml` | 44–53 | 10 | 0.9686 ± 0.0255 | 0.646 | 0.0 | 6/10 | 10/10 · 6/10 |
| ours(6 水準) | `pmd_mlp05.yaml` | 44–53 | 10 | 0.9887 ± 0.0120 | 0.536 | 0.5 | 5/10 | 10/10 · 5/10 |
| ours(6 水準) | `pmd_mlp07.yaml` | 44–53 | 10 | 0.9864 ± 0.0278 | 0.599 | 0.0 | 6/10 | 10/10 · 6/10 |
| ours(6 水準) | `pmd_mlp10.yaml` | 44–53 | 10 | 0.9915 ± 0.0105 | 0.875 | 2.0 | 4/10 | 10/10 · 4/10 |
| Song(6 水準、公式既定) | `pmd_mlp01.yaml` | 44–53 | 10 | 0.6566 ± 0.1139 | 1.933 | 3.5 | 0/10 | 0/10 · 0/10 |
| Song(6 水準、公式既定) | `pmd_mlp02.yaml` | 44–53 | 10 | 0.7375 ± 0.0986 | 1.900 | 4.0 | 0/10 | 0/10 · 0/10 |
| Song(6 水準、公式既定) | `pmd_mlp03.yaml` | 44–53 | 10 | 0.8179 ± 0.0753 | 2.082 | 4.5 | 0/10 | 2/10 · 0/10 |
| Song(6 水準、公式既定) | `pmd_mlp05.yaml` | 44–53 | 10 | 0.9387 ± 0.0293 | 1.335 | 2.5 | 1/10 | 9/10 · 1/10 |
| Song(6 水準、公式既定) | `pmd_mlp07.yaml` | 44–53 | 10 | 0.9824 ± 0.0028 | 1.141 | 3.0 | 1/10 | 10/10 · 1/10 |
| Song(6 水準、公式既定) | `pmd_mlp10.yaml` | 44–53 | 10 | 0.9943 ± 0.0031 | 1.072 | 4.0 | 2/10 | 10/10 · 2/10 |
| Song(B_sparsity を 1e-3 に揃えた公平版) | `pmd_mlp03.yaml` | 44–53 | 10 | 0.8192 ± 0.0740 | 1.737 | 3.5 | 0/10 | 2/10 · 0/10 |
| Song(B_sparsity を 1e-3 に揃えた公平版) | `pmd_mlp05.yaml` | 44–53 | 10 | 0.9389 ± 0.0354 | 1.163 | 2.5 | 1/10 | 9/10 · 1/10 |
| Song(B_sparsity を 1e-3 に揃えた公平版) | `pmd_mlp10.yaml` | 44–53 | 10 | 0.9950 ± 0.0029 | 0.938 | 2.5 | 2/10 | 10/10 · 2/10 |

- 図表: 主図(MCC / SHD / 成功 seed 数の 3 パネル) — `make_nonlinearity_figure.py --out ../results/figures`
- 図表: Figure 3 形式の定性図(可逆 MLP 混合 1−R²=28.07%、seed 52) — `make_paper_figure.py '../results/synthetic/*ours_mlp03_s52' --out-dir ../results/figures`
- 図表: 本手法 対 Song の並置図(同一データ・同一 seed。本文推奨) — `make_compare_figure.py --ours '../results/synthetic/*ours_mlp03_s52' --song '../results/synthetic/*songcc_mlp03_s52' --note '1-R^2 = 28.07% (invertible MLP mixing)' --out ../results/figures`

## scale

**主張**: MCC は次元に頑健(h_dim=8 で 10/10)だが構造の完全復元は h_dim=5 の時点で 0/10。劣化は 3→5 の段差が最大

一次記録: RESEARCH_LOG 2026-08-04、results.html#scale

| 条件 | config | seeds | n | MCC | B+M | SHD 中央値 | SHD=0 | DoD(MCC / SHD) |
|---|---|---|---|---|---|---|---|---|
| h_dim=5 / 8(h_dim=3 は standard を流用) | `pmd_h5.yaml` | 44–53 | 10 | 0.9772 ± 0.0364 | 1.639 | 3.0 | 0/10 | 9/10 · 0/10 |
| h_dim=5 / 8(h_dim=3 は standard を流用) | `pmd_h8.yaml` | 44–53 | 10 | 0.9797 ± 0.0132 | 3.057 | 6.5 | 0/10 | 10/10 · 0/10 |

- 図表: 次元ごとの集計表(SHD/エッジで正規化した DoD つき) — `aggregate.py --title 'スケール実験(50k × 10 seeds)' --group 'h_dim 3=../results/synthetic/*a8fixed50k_s*' --group 'h_dim 5=../results/synthetic/*ours_h5_50k_s*' --group 'h_dim 8=../results/synthetic/*ours_h8_50k_s*' --out ../results/synthetic/summary_scale_hdim`

## overcompleteness

**主張**: 高次元での劣化の主因は過完備度。z_dim/h_dim を 4→2→1 と下げると h_dim=8 の全指標が単調に改善し、比 1 では MCC が Song と同等・構造は有意に上回る

一次記録: RESEARCH_LOG 2026-08-04、results.html#capacity

| 条件 | config | seeds | n | MCC | B+M | SHD 中央値 | SHD=0 | DoD(MCC / SHD) |
|---|---|---|---|---|---|---|---|---|
| h_dim=8 線形条件 比 4 / 2 / 1 | `pmd_h8_nl00.yaml` | 44–53 | 10 | 0.9258 ± 0.0510 | 5.147 | 14.5 | 0/10 | 6/10 · 0/10 |
| h_dim=8 線形条件 比 4 / 2 / 1 | `pmd_h8_nl00_z2.yaml` | 44–53 | 10 | 0.9615 ± 0.0471 | 3.379 | 9.0 | 0/10 | 8/10 · 0/10 |
| h_dim=8 線形条件 比 4 / 2 / 1 | `pmd_h8_nl00_z1.yaml` | 44–53 | 10 | 0.9901 ± 0.0008 | 2.435 | 6.5 | 0/10 | 10/10 · 0/10 |
| MLP 28.07% 比 4 / 2 / 1 | `pmd_mlp03.yaml` | 44–53 | 10 | 0.9686 ± 0.0255 | 0.646 | 0.0 | 6/10 | 10/10 · 6/10 |
| MLP 28.07% 比 4 / 2 / 1 | `pmd_mlp03_z2.yaml` | 44–53 | 10 | 0.9611 ± 0.0694 | 0.544 | 0.0 | 7/10 | 9/10 · 7/10 |
| MLP 28.07% 比 4 / 2 / 1 | `pmd_mlp03_z1.yaml` | 44–53 | 10 | 0.9823 ± 0.0146 | 0.495 | 0.0 | 9/10 | 10/10 · 9/10 |
| h_dim=5 比 2 / 1(比 4 は scale の ours_h5_50k を流用) | `pmd_h5_z2.yaml` | 44–53 | 10 | 0.9861 ± 0.0260 | 1.083 | 1.0 | 2/10 | 10/10 · 6/10 |
| h_dim=5 比 2 / 1(比 4 は scale の ours_h5_50k を流用) | `pmd_h5_z1.yaml` | 44–53 | 10 | 0.9958 ± 0.0007 | 0.879 | 0.0 | 7/10 | 10/10 · 8/10 |

- 図表: 過完備度の集計表 — `aggregate.py --title '過完備度スイープ' --group 'h8 比4=../results/synthetic/*ours_h8nl00_s*' --group 'h8 比2=../results/synthetic/*ours_h8nl00z2_s*' --group 'h8 比1=../results/synthetic/*ours_h8nl00z1_s*' --group 'mlp03 比4=../results/synthetic/*ours_mlp03_s*' --group 'mlp03 比2=../results/synthetic/*ours_mlp03z2_s*' --group 'mlp03 比1=../results/synthetic/*ours_mlp03z1_s*' --out ../results/synthetic/summary_capacity`
- 図表: 過完備度スイープ(h_dim=5 水準) — `aggregate.py --title 'h_dim=5 過完備度スイープ' --group '比4=../results/synthetic/*ours_h5_50k_s*' --group '比2=../results/synthetic/*ours_h5z2_s*' --group '比1=../results/synthetic/*ours_h5z1_s*' --out ../results/synthetic/summary_capacity_h5`

## overcompleteness_matched

**主張**: 非線形度を 1-R^2 = 28.07% に揃えると、支配的要因は過完備度ではなく次元(h_dim vs SHD/edge rho=+0.667 対 比 rho=+0.284)。比の効きが有意なのは h_dim=8 のみで、その h_dim=8 は比 1 まで下げても SHD=0 が 0/10。2026-09-04 の「主因は過完備度」を否定する系列

一次記録: RESEARCH_LOG 2026-09-06

| 条件 | config | seeds | n | MCC | B+M | SHD 中央値 | SHD=0 | DoD(MCC / SHD) |
|---|---|---|---|---|---|---|---|---|
| h_dim=5 比 4 / 2 / 1(MLP 28.078%、slope=0.2732) | `pmd_h5_nl28.yaml` | 44–53 | 10 | 0.9650 ± 0.0304 | 1.093 | 1.0 | 4/10 | 9/10 · 7/10 |
| h_dim=5 比 4 / 2 / 1(MLP 28.078%、slope=0.2732) | `pmd_h5_nl28_z2.yaml` | 44–53 | 10 | 0.9354 ± 0.1055 | 1.196 | 2.0 | 1/10 | 8/10 · 2/10 |
| h_dim=5 比 4 / 2 / 1(MLP 28.078%、slope=0.2732) | `pmd_h5_nl28_z1.yaml` | 44–53 | 10 | 0.9883 ± 0.0051 | 0.895 | 0.0 | 8/10 | 10/10 · 10/10 |
| h_dim=8 比 2 / 1(MLP 28.087%、slope=0.224。比 4 は ours_h8nl28 を流用) | `pmd_h8_nl28_z2.yaml` | 44–53 | 10 | 0.9094 ± 0.1098 | 3.233 | 5.5 | 0/10 | 7/10 · 0/10 |
| h_dim=8 比 2 / 1(MLP 28.087%、slope=0.224。比 4 は ours_h8nl28 を流用) | `pmd_h8_nl28_z1.yaml` | 44–53 | 10 | 0.9694 ± 0.0321 | 2.309 | 3.5 | 0/10 | 9/10 · 1/10 |

- 図表: 非線形度を揃えた過完備度スイープ(3 水準 × 比 3) — `aggregate.py --title '過完備度スイープ(1-R^2 = 28.07% に統一)' --group 'h3 比4=../results/synthetic/*ours_mlp03_s*' --group 'h3 比2=../results/synthetic/*ours_mlp03z2_s*' --group 'h3 比1=../results/synthetic/*ours_mlp03z1_s*' --group 'h5 比4=../results/synthetic/*ours_h5nl28_s*' --group 'h5 比2=../results/synthetic/*ours_h5nl28z2_s*' --group 'h5 比1=../results/synthetic/*ours_h5nl28z1_s*' --group 'h8 比4=../results/synthetic/*ours_h8nl28_s*' --group 'h8 比2=../results/synthetic/*ours_h8nl28z2_s*' --group 'h8 比1=../results/synthetic/*ours_h8nl28z1_s*' --out ../results/synthetic/summary_capacity_matched`

## encoder_capacity_h8

**主張**: エンコーダ容量には最適値がある。h_dim=8 で hidden_dim 64->128 は MCC 0.8813->0.9355 / F1 0.719->0.810 と改善するが、256 は 64 より悪い(MCC 0.7208 / F1 0.654)。いずれも SHD=0 は 0/10 で、表現の質を上げても完全復元には届かない。ただし F1 0.810 は同一条件の Song(0.557)を大きく上回るので「全滅」ではない

一次記録: RESEARCH_LOG 2026-09-08(続報)

| 条件 | config | seeds | n | MCC | B+M | SHD 中央値 | SHD=0 | DoD(MCC / SHD) |
|---|---|---|---|---|---|---|---|---|
| h_dim=8 hidden_dim 128 / 256(64 は ours_h8nl28 を流用) | `pmd_h8_nl28_hd128.yaml` | 44–53 | 10 | 0.9355 ± 0.0471 | 3.073 | 6.0 | 0/10 | 8/10 · 0/10 |
| h_dim=8 hidden_dim 128 / 256(64 は ours_h8nl28 を流用) | `pmd_h8_nl28_hd256.yaml` | 44–53 | 10 | 0.7208 ± 0.1676 | 4.597 | 9.0 | 0/10 | 2/10 · 0/10 |

- 図表: 容量スイープ(h_dim=8、hidden_dim 64/128/256) — `aggregate.py --title 'エンコーダ容量スイープ(h_dim=8, 1-R^2=28.09%)' --group 'hidden 64=../results/synthetic/*ours_h8nl28_s*' --group 'hidden 128=../results/synthetic/*ours_h8hd128_s*' --group 'hidden 256=../results/synthetic/*ours_h8hd256_s*' --out ../results/synthetic/summary_encoder_capacity`

## scale_x_nonlinearity

**主張**: h_dim=8 では強い非線形で差が拡大(MCC 0.88 対 0.63)する一方、線形条件では Song が上。適度な非線形性が同定を助ける U 字も実在

一次記録: RESEARCH_LOG 2026-08-02、results.html#h8nl

| 条件 | config | seeds | n | MCC | B+M | SHD 中央値 | SHD=0 | DoD(MCC / SHD) |
|---|---|---|---|---|---|---|---|---|
| ours(3 水準) | `pmd_h8_nl00.yaml` | 44–53 | 10 | 0.9258 ± 0.0510 | 5.147 | 14.5 | 0/10 | 6/10 · 0/10 |
| ours(3 水準) | `pmd_h8_nl10.yaml` | 44–53 | 10 | 0.9700 ± 0.0471 | 2.961 | 6.0 | 0/10 | 9/10 · 0/10 |
| ours(3 水準) | `pmd_h8_nl28.yaml` | 44–53 | 10 | 0.8813 ± 0.1108 | 3.871 | 8.0 | 0/10 | 6/10 · 0/10 |
| Song(3 水準) | `pmd_h8_nl00.yaml` | 44–53 | 10 | 0.9896 ± 0.0025 | 3.542 | 10.0 | 0/10 | 10/10 · 0/10 |
| Song(3 水準) | `pmd_h8_nl10.yaml` | 44–53 | 10 | 0.9295 ± 0.0107 | 4.425 | 13.0 | 0/10 | 10/10 · 0/10 |
| Song(3 水準) | `pmd_h8_nl28.yaml` | 44–53 | 10 | 0.6308 ± 0.0456 | 5.719 | 12.5 | 0/10 | 0/10 · 0/10 |

- 図表: h_dim=8 の非線形性スイープ表 — `aggregate.py --title 'h_dim=8 × 非線形性' --group 'ours 0%=../results/synthetic/*ours_h8nl00_s*' --group 'ours 10.5%=../results/synthetic/*ours_h8nl10_s*' --group 'ours 28.1%=../results/synthetic/*ours_h8nl28_s*' --group 'song 0%=../results/synthetic/*song_h8nl00_s*' --group 'song 10.5%=../results/synthetic/*song_h8nl10_s*' --group 'song 28.1%=../results/synthetic/*song_h8nl28_s*' --out ../results/synthetic/summary_scale_nl`

## negative_sampling

**主張**: GCL の負例は積分布から引くのが理論的要件。誤ラベル率を上げると MCC のみ有意に悪化(60 runs、ρ=−0.272)。サンプラー切り替えは動作範囲が縮むため不採用

一次記録: RESEARCH_LOG 2026-08-02 / 2026-08-04、results.html#negsample

| 条件 | config | seeds | n | MCC | B+M | SHD 中央値 | SHD=0 | DoD(MCC / SHD) |
|---|---|---|---|---|---|---|---|---|
| 誤ラベル率スイープ(6 水準) | `pmd_mis000.yaml` | 44–53 | 10 | 0.9934 ± 0.0096 | 0.671 | 0.0 | 7/10 | 10/10 · 7/10 |
| 誤ラベル率スイープ(6 水準) | `pmd_mis003.yaml` | 44–53 | 10 | 0.9929 ± 0.0093 | 0.729 | 0.5 | 5/10 | 10/10 · 5/10 |
| 誤ラベル率スイープ(6 水準) | `pmd_mis006.yaml` | 44–53 | 10 | 0.9876 ± 0.0206 | 0.863 | 0.0 | 6/10 | 10/10 · 6/10 |
| 誤ラベル率スイープ(6 水準) | `pmd_mis0125.yaml` | 44–53 | 10 | 0.9904 ± 0.0131 | 0.776 | 0.0 | 6/10 | 10/10 · 6/10 |
| 誤ラベル率スイープ(6 水準) | `pmd_mis025.yaml` | 44–53 | 10 | 0.9906 ± 0.0113 | 0.917 | 0.5 | 5/10 | 10/10 · 5/10 |
| 誤ラベル率スイープ(6 水準) | `pmd_mis050.yaml` | 44–53 | 10 | 0.9725 ± 0.0521 | 0.908 | 1.5 | 4/10 | 9/10 · 4/10 |
| 素の randperm(tanh 混合 / MLP 2 水準) | `pmd_negnaive.yaml` | 44–53 | 10 | 0.9970 ± 0.0035 | 0.524 | 0.0 | 8/10 | 10/10 · 8/10 |
| 素の randperm(tanh 混合 / MLP 2 水準) | `pmd_mlp02_nn.yaml` | 44–53 | 10 | 0.8793 ± 0.1303 | 0.973 | 1.5 | 3/10 | 7/10 · 3/10 |
| 素の randperm(tanh 混合 / MLP 2 水準) | `pmd_mlp03_nn.yaml` | 44–53 | 10 | 0.9516 ± 0.0417 | 0.899 | 2.0 | 0/10 | 9/10 · 0/10 |

- 図表: 負例分布の実測(積分布からの KL) — `test_negative_sampling.py`
- 図表: 誤ラベル率スイープの表 — `aggregate.py --title '誤ラベル率スイープ' --group '0.000=../results/synthetic/*ours_mis000_s*' --group '0.030=../results/synthetic/*ours_mis003_s*' --group '0.060=../results/synthetic/*ours_mis006_s*' --group '0.125=../results/synthetic/*ours_mis0125_s*' --group '0.250=../results/synthetic/*ours_mis025_s*' --group '0.500=../results/synthetic/*ours_mis050_s*' --out ../results/synthetic/summary_mislabel`

## gcl_ablation

**主張**: スパース最小性を正しく効かせた条件(1e-3)でも 5/5 seeds で GCL 優位。スパース性と GCL は役割が別

一次記録: RESEARCH_LOG 2026-07-22、findings.html

| 条件 | config | seeds | n | MCC | B+M | SHD 中央値 | SHD=0 | DoD(MCC / SHD) |
|---|---|---|---|---|---|---|---|---|
| GCL あり / なし(100k × 5 seeds) | `paper_min_delta.yaml` | 44–48 | 5 | 0.9936 ± 0.0089 | 0.629 | 0.0 | 4/5 | 5/5 · 4/5 |
| GCL あり / なし(100k × 5 seeds) | `paper_min_delta_nogcl.yaml` | 44–48 | 5 | 0.9313 ± 0.0822 | 1.490 | 2.0 | 0/5 | 4/5 · 0/5 |

- 図表: GCL ablation 表 — `aggregate.py --title 'GCL ablation(1e-3, 100k × 5 seeds)' --group 'GCLあり=../results/synthetic/*sp1e3_100k_s*' --group 'GCLなし=../results/synthetic/*nogcl1e3_s*' --out ../results/synthetic/summary_gcl_ablation`

## component_ablation

**主張**: notears は最悪ケースの抑制に効き、anchor は 5/5 seeds で偽エッジを作る(外す判断が本学習でも支持された)

一次記録: RESEARCH_LOG 2026-07-26、results.html#ablation

| 条件 | config | seeds | n | MCC | B+M | SHD 中央値 | SHD=0 | DoD(MCC / SHD) |
|---|---|---|---|---|---|---|---|---|
| notears なし / anchor 復活(100k × 5 seeds) | `pmd_nonotears.yaml` | 44–48 | 5 | 0.9851 ± 0.0252 | 1.571 | 0.0 | 3/5 | 5/5 · 3/5 |
| notears なし / anchor 復活(100k × 5 seeds) | `pmd_anchor.yaml` | 44–48 | 5 | 0.9886 ± 0.0142 | 0.868 | 1.0 | 0/5 | 5/5 · 0/5 |

- 図表: コンポーネント ablation 表 — `aggregate.py --title 'Phase B ablation(100k × 5 seeds)' --group 'baseline=../results/synthetic/*sp1e3_100k_s*' --group 'notearsなし=../results/synthetic/*nonotears*_s*' --group 'anchorあり=../results/synthetic/*anchor_s*' --out ../results/synthetic/summary_phaseB_ablation`

## baselines

**主張**: 二段構え(SAE + 事後 VAR-LiNGAM)は失敗し、同時学習の必要性が示せる。Linear IDOL は Song とは別手法なので付録扱い

一次記録: RESEARCH_LOG 2026-07-27 / 2026-07-29、results.html#baseline

| 条件 | config | seeds | n | MCC | B+M | SHD 中央値 | SHD=0 | DoD(MCC / SHD) |
|---|---|---|---|---|---|---|---|---|
| SAE + 事後 VAR-LiNGAM | `paper_min_delta.yaml` | 44–48 | 5 | 0.7632 ± 0.1235 | 3.683 | 6.0 | 0/5 | 1/5 · 0/5 |
| Linear IDOL(縮退を潰した設定。付録) | `paper_min_delta.yaml` | 44–48 | 5 | 0.6071 ± 0.0211 | 3.401 | 6.0 | 0/5 | 0/5 · 0/5 |

- 図表: ベースライン比較表 — `aggregate.py --title 'ベースライン比較(100k × 5 seeds)' --group 'GCL-SAE=../results/synthetic/*sp1e3_100k_s*' --group 'SAE+VAR-LiNGAM=../results/synthetic/*baseline_sae_lingam_s*' --group 'Linear IDOL(付録)=../results/synthetic/*baseline_linear_idol_s*' --out ../results/synthetic/summary_baselines`

## ladder_songdata

**主張**: 原論文が数値を出していない実験の数値化。Song の手法 × Song のプロトコルは MCC 0.9914 だが SHD 中央値 2.0 で、Figure 3 の見た目ほど構造は復元できていない。本手法を同じデータ設定に置くと劣る(= 梯子の段1)が、これはモデル構造の違いによるもので手法の優劣ではない

一次記録: RESEARCH_LOG 2026-07-29、timeline.html

| 条件 | config | seeds | n | MCC | B+M | SHD 中央値 | SHD=0 | DoD(MCC / SHD) |
|---|---|---|---|---|---|---|---|---|
| ours(Song のデータ設定 = 梯子の段1、劣るのが既知) | `repro_song_gcl.yaml` | 44–53 | 10 | 0.8645 ± 0.0060 | 2.842 | 2.5 | 0/10 | 0/10 · 0/10 |
| Song 公式実装 | `repro_song.yaml` | 44–53 | 10 | 0.9914 ± 0.0051 | 1.193 | 2.0 | 1/10 | 10/10 · 1/10 |

- 図表: 梯子表(Song のプロトコル上での両手法) — `aggregate.py --title '梯子: Song のデータ設定' --group 'ours(段1)=../results/synthetic/*ours_songdata_s*' --group 'Song 公式=../results/synthetic/*song_songdata_s*' --out ../results/synthetic/summary_expA`

## cost

**主張**: 非線形化の代償を払っていない(Song 比 d=256 で 2.30 倍・次元とともに縮む)。Jacobian は次元とバッチの両方に比例し、d=256 で本手法の学習ステップ全体の 1.75 倍の時間・6.08 倍のメモリ

一次記録: RESEARCH_LOG 2026-08-02 / 2026-08-04、results.html#cost

- スクリプト: `measure_cost.py --dims 4,8,16,32,64,128,256 --methods ours,song,jacobian --n-jacobian batch --device cpu --out-name cost_scaling_fairjac_cpu.json` — 出力あり
- スクリプト: `measure_cost.py --dims 4,8,16,32,64,128,256 --methods ours,song,jacobian --n-jacobian batch --device mps --out-name cost_scaling_fairjac_mps.json` — 出力あり
- スクリプト: `measure_cost.py --batches 128,256,512,1024,2048,4096 --dim 32 --methods ours,song,jacobian,jacobian_full --device cpu` — 出力あり
- スクリプト: `measure_cost.py --batches 128,256,512,1024,2048,4096 --dim 32 --methods ours,song,jacobian,jacobian_full --device mps` — 出力あり
- 図表: 計算量図(次元軸) — `make_cost_figure.py`
- 図表: 計算量図(バッチ軸 × CPU/GPU) — `make_cost_batch_figure.py`

## a8_competitors

**主張**: 原論文の真値は A8 違反で、L0・L1・非巡回性のどれでも排除できない競合解が実在する。a8_fixed では 145 競合すべてが排除される

一次記録: RESEARCH_LOG 2026-08-02、method.html#a8

- スクリプト: `test_a8_competitor.py` — 出力未確認
- 図表: A8 競合解表 — `test_a8_competitor.py --out ../results/synthetic/summary_a8_competitors.md`

