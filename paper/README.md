# 論文に載せる図表

`synthetic/reproduce.py --export-paper` が `results/` からコピーして生成する。
**このフォルダを直接編集しない**(次回の書き出しで上書きされる)。
図表そのものを直すときは生成コマンド側を直し、`--assets` → `--export-paper` の順で回す。

| ファイル | 実験 | 内容 | 生成元 |
|---|---|---|---|
| `fig1_nonlinearity.pdf` | nonlinearity_main | 主図(MCC / SHD / 成功 seed 数の 3 パネル) | `../results/figures/fig_nonlinearity.pdf` |
| `fig1_nonlinearity.png` | nonlinearity_main | 主図(MCC / SHD / 成功 seed 数の 3 パネル) | `../results/figures/fig_nonlinearity.png` |
| `fig2_compare_ours_song.png` | nonlinearity_main | 本手法 対 Song の並置図(同一データ・同一 seed。本文推奨) | `../results/figures/compare_ours_song_ours_mlp03_s52.png` |
| `fig3_cost_dim.pdf` | cost | 計算量図(次元軸) | `../results/figures/fig_cost.pdf` |
| `fig3_cost_dim.png` | cost | 計算量図(次元軸) | `../results/figures/fig_cost.png` |
| `fig4_cost_batch.pdf` | cost | 計算量図(バッチ軸 × CPU/GPU) | `../results/figures/fig_cost_batch.pdf` |
| `fig4_cost_batch.png` | cost | 計算量図(バッチ軸 × CPU/GPU) | `../results/figures/fig_cost_batch.png` |
| `figA1_qualitative_mlp.png` | nonlinearity_main | Figure 3 形式の定性図(可逆 MLP 混合 1−R²=28.07%、seed 52) | `../results/figures/paper_figure3_20260731_022830_ours_mlp03_s52.png` |
| `figA2_qualitative_standard.png` | standard | Figure 3 形式の定性図(tanh 混合。10 seeds の中央値 = s44) | `../results/figures/paper_figure3_20260728_234343_a8fixed50k_s44.png` |
| `tab1_scale.md` | scale | 次元ごとの集計表(SHD/エッジで正規化した DoD つき) | `../results/synthetic/summary_scale_hdim.md` |
| `tab2_overcompleteness.md` | overcompleteness | 過完備度の集計表 | `../results/synthetic/summary_capacity.md` |
| `tab3_scale_x_nonlinearity.md` | scale_x_nonlinearity | h_dim=8 の非線形性スイープ表 | `../results/synthetic/summary_scale_nl.md` |
| `tab4_gcl_ablation.md` | gcl_ablation | GCL ablation 表 | `../results/synthetic/summary_gcl_ablation.md` |
| `tab5_component_ablation.md` | component_ablation | コンポーネント ablation 表 | `../results/synthetic/summary_phaseB_ablation.md` |
| `tab6_baselines.md` | baselines | ベースライン比較表 | `../results/synthetic/summary_baselines.md` |
| `tab7_a8_competitors.md` | a8_competitors | A8 競合解表 | `../results/synthetic/summary_a8_competitors.md` |
| `tabA1_mislabel.md` | negative_sampling | 誤ラベル率スイープの表 | `../results/synthetic/summary_mislabel.md` |
| `tabA2_ladder_songdata.md` | ladder_songdata | 梯子表(Song のプロトコル上での両手法) | `../results/synthetic/summary_expA.md` |

## 生成コマンド

- `fig1_nonlinearity.pdf`: `make_nonlinearity_figure.py --out ../results/figures`
- `fig2_compare_ours_song.png`: `make_compare_figure.py --ours '../results/synthetic/*ours_mlp03_s52' --song '../results/synthetic/*songcc_mlp03_s52' --note '1-R^2 = 28.07% (invertible MLP mixing)' --out ../results/figures`
- `fig3_cost_dim.pdf`: `make_cost_figure.py`
- `fig4_cost_batch.pdf`: `make_cost_batch_figure.py`
- `figA1_qualitative_mlp.png`: `make_paper_figure.py '../results/synthetic/*ours_mlp03_s52' --out-dir ../results/figures`
- `figA2_qualitative_standard.png`: `make_paper_figure.py '../results/synthetic/*a8fixed50k_s44' --out-dir ../results/figures`
- `tab1_scale.md`: `aggregate.py --title 'スケール実験(50k × 10 seeds)' --group 'h_dim 3=../results/synthetic/*a8fixed50k_s*' --group 'h_dim 5=../results/synthetic/*ours_h5_50k_s*' --group 'h_dim 8=../results/synthetic/*ours_h8_50k_s*' --out ../results/synthetic/summary_scale_hdim`
- `tab2_overcompleteness.md`: `aggregate.py --title '過完備度スイープ' --group 'h8 比4=../results/synthetic/*ours_h8nl00_s*' --group 'h8 比2=../results/synthetic/*ours_h8nl00z2_s*' --group 'h8 比1=../results/synthetic/*ours_h8nl00z1_s*' --group 'mlp03 比4=../results/synthetic/*ours_mlp03_s*' --group 'mlp03 比2=../results/synthetic/*ours_mlp03z2_s*' --group 'mlp03 比1=../results/synthetic/*ours_mlp03z1_s*' --out ../results/synthetic/summary_capacity`
- `tab3_scale_x_nonlinearity.md`: `aggregate.py --title 'h_dim=8 × 非線形性' --group 'ours 0%=../results/synthetic/*ours_h8nl00_s*' --group 'ours 10.5%=../results/synthetic/*ours_h8nl10_s*' --group 'ours 28.1%=../results/synthetic/*ours_h8nl28_s*' --group 'song 0%=../results/synthetic/*song_h8nl00_s*' --group 'song 10.5%=../results/synthetic/*song_h8nl10_s*' --group 'song 28.1%=../results/synthetic/*song_h8nl28_s*' --out ../results/synthetic/summary_scale_nl`
- `tab4_gcl_ablation.md`: `aggregate.py --title 'GCL ablation(1e-3, 100k × 5 seeds)' --group 'GCLあり=../results/synthetic/*sp1e3_100k_s*' --group 'GCLなし=../results/synthetic/*nogcl1e3_s*' --out ../results/synthetic/summary_gcl_ablation`
- `tab5_component_ablation.md`: `aggregate.py --title 'Phase B ablation(100k × 5 seeds)' --group 'baseline=../results/synthetic/*sp1e3_100k_s*' --group 'notearsなし=../results/synthetic/*nonotears*_s*' --group 'anchorあり=../results/synthetic/*anchor_s*' --out ../results/synthetic/summary_phaseB_ablation`
- `tab6_baselines.md`: `aggregate.py --title 'ベースライン比較(100k × 5 seeds)' --group 'GCL-SAE=../results/synthetic/*sp1e3_100k_s*' --group 'SAE+VAR-LiNGAM=../results/synthetic/*baseline_sae_lingam_s*' --group 'Linear IDOL(付録)=../results/synthetic/*baseline_linear_idol_s*' --out ../results/synthetic/summary_baselines`
- `tab7_a8_competitors.md`: `test_a8_competitor.py --out ../results/synthetic/summary_a8_competitors.md`
- `tabA1_mislabel.md`: `aggregate.py --title '誤ラベル率スイープ' --group '0.000=../results/synthetic/*ours_mis000_s*' --group '0.030=../results/synthetic/*ours_mis003_s*' --group '0.060=../results/synthetic/*ours_mis006_s*' --group '0.125=../results/synthetic/*ours_mis0125_s*' --group '0.250=../results/synthetic/*ours_mis025_s*' --group '0.500=../results/synthetic/*ours_mis050_s*' --out ../results/synthetic/summary_mislabel`
- `tabA2_ladder_songdata.md`: `aggregate.py --title '梯子: Song のデータ設定' --group 'ours(段1)=../results/synthetic/*ours_songdata_s*' --group 'Song 公式=../results/synthetic/*song_songdata_s*' --out ../results/synthetic/summary_expA`
