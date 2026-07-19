# 研究ログ — GCL-SAE

各実装ファイル冒頭に散在していた知見・失敗の記録をここに集約する。
**以後、新しい実験知見はこのファイルに追記していく**(新しいものを上に)。

---

## 2026-07-19: 先行研究(Song et al.)との照合 — ドメイン構造は本研究の独自拡張と確認

先行研究の正体を確定: **Xiangchen Song et al. "LLM Interpretability with Identifiable
Temporal-Instantaneous Representation" (arXiv:2509.23323)**、コードは
[xiangchensong/temp-inst-sae](https://github.com/xiangchensong/temp-inst-sae)。
本リポジトリはこのコードのフォークで、`synthetic/legacy/complete-3.py`・`scratch.py`・
`utils.py`・`examples/` は import パスと MPS 対応以外**原論文コードとバイト同一**。

照合で確定した重要事実:

1. **原論文の合成実験にはドメイン変数 u が存在しない**。ノイズは laplace(0, scale) 固定
   (平均0・単一スケール)で、同定は**非ガウス性(原論文 A4)ベース・線形観測**。
   ドメイン構造(num_domains, domain_mu, domain_scale)と GCL は本研究が非線形拡張の
   ために独自に追加したもの。したがってドメイン設計の変更は原論文の結果との比較可能性を
   一切損なわない(比較対象がそもそも存在しない)。原論文プロトコルの再現は
   `legacy/complete-3.py` が担っており未改変。
2. **用語の誤り: コード中の「A3条件 (num_domains ≥ h_dim*k+1)」は原論文の A3 ではない**。
   原論文の仮定は A1: ノイズ iid・成分独立 / A2: ランク条件(A のフル列ランク等)/
   A3: VAR 安定性(根が単位円内)/ A4: 非ガウス性 / A5(Corollary 1): アンカー
   (列サポートの一意性)。「2n+1 個のドメイン」は Hyvärinen 系 GCL(補助変数つき
   非線形ICA)の sufficient variability 条件由来で、本研究が持ち込んだもの。
   ドキュメント・コードコメントの「A3」表記は「SV条件(sufficient variability)」等に
   要改称(論文執筆時の混乱防止)。
3. 診断1の「per-dim 化が必要」という結論は GCL 文献の標準的要請
   (十分統計量の変動行列のフルランク性は成分ごとに異なる変動を要求)と整合。
   共有 mu/scale では変動行列がランク不足になるという理解で正しい。
4. 原論文も h_0 ~ U(0,1)・length=1 だが、線形・非ガウス性ルートの同定なので
   B の識別が回帰信号に依存する度合いが異なる。本研究のドメイン平均シフト
   (mu_range 5.0)がこの弱い h_0 信号を圧倒した、という診断1の構図とも整合。

## 2026-07-19: Phase A 診断1(オラクル診断)— 未収束の根本原因はデータ生成設計

`test6_oracle_causal_gcl.py` を新設。エンコーダを除外し真の h を `estimate_prior`
(本番と同一コードパス)に直接与え、B・M・GCLスコアラーだけを学習させる切り分け実験。
結果は `results/synthetic/*_oracle_diag1/results.json` に保存。

**結果: 現行のデータ生成のままではオラクルでも (B,M) を復元できない**
(full: B_err 4.25 / M_err 1.97、no_kl: B が発散、no_gcl も失敗。10k steps, seed 44)。
つまり未収束はエンコーダ結合の問題ではなく、目的関数が現行データ上で真の構造を
最適解にしていない。原因は以下の3点と特定:

1. **ドメインパラメータの全成分共有(A3ランク違反)**: `generate_synthetic_data` は
   domain_mu / domain_scale を linspace で作り全成分に `np.repeat` していた。
   eps の成分が u の条件付きで交換可能になり判別器が成分の混ぜ替えを検出できない。
   ドメイン間変動も実質2次元で、A3 の rank = 2·h_dim+1 = 7 を num_domains=8 でも
   満たさない(既存チェックはドメイン数しか見ていない)。
   → 成分ごとに独立な mu/scale(per-dim)にすると eps_corr 0.53→0.92。
2. **h_0 ~ U(0,1) の分散不足で B が識別不能**: length=1 のため B の情報は 1 遷移のみ。
   h_0 の std 0.29 に対しノイズ std は mu_range=5.0 で 3〜5 であり、B·h_0 項が埋もれ、
   定数成分(平均0.5)は判別器の per-domain パラメータに吸収される。
   → `h0_scale=5`(h_0 ~ U(0,5))で B_err 5.4→0.41。wd=0 は効果なし(wd犯人説は棄却)。
3. **anchor_support_loss がゼロ列と矛盾**: 真の M の第3列は全ゼロだが、anchor 損失は
   「各列に margin=0.1 以上の排他的エントリ」を強制するため偽エントリ(≈0.11〜0.16)を
   作る。→ anchor_M=0 で M_err 0.50→0.28、B_err 0.45→0.27。

**確定した最良オラクル設定**: per-dim ドメイン + h0_scale=5 + mu_range=1.0 + anchor_M=0
→ B_err 0.27 / M_err 0.28(残差は kl_div の縮小バイアス程度。M[1,0]: 0.166 vs 真値 0.2)。
10k→30k steps で改善しないプラトー確認済み(学習不足ではない)。

**覆った過去の知見**:
- 「診断Aで mu_range=5.0 確定」は判別器損失の低下だけを見た結論で、構造復元には
  **逆効果**(ノイズが力学信号を圧倒する)。mu_range は 1.0 前後が良い。
- gcl_loss < chance×0.7 という「GCL学習成功」判定も構造復元と一致しない
  (mu=1.0 では判定未達のまま構造はほぼ復元される)。
- 診断2〜5(ステップ延長・warmup ablation 等)は現行データ生成の上では無意味。
  データ生成の再設計が先。

コード変更(いずれもデフォルト挙動は不変・後方互換):
`gcl_sae/data.py` に `domain_mu`/`domain_scale`(per-dim 行列指定)と `h0_scale` を追加。

## 2026-07-19: リポジトリ整理・パッケージ化

- `synthetic_gcl_v4_negsampling_fixed.py` を `gcl_sae/` パッケージ + `train.py` + `configs/*.yaml` に分割。500ステップの短縮ランで新旧のモデルパラメータが**ビット単位で完全一致**することを確認(等価リファクタ)。
- 旧バージョン8ファイルは `synthetic/legacy/` へ移動(変遷は `legacy/README.md`)。
- 実験結果のローカル保存を導入: `results/synthetic/<timestamp>_<tag>/` に config / history.jsonl / metrics.json / 図 / model.pt。従来は wandb のみだった。

## 2026-07 中旬: 診断A・テスト5 — GCL 単体の収束性(v4 時点)

- **背景**: 負例サンプリング修正(下記)後も `num_domains=8` の本学習でほぼ学習が進まない。
- GCL スコアラー単体を切り出し、真の分布から直接 eps を与えて診断(`test5.py`)。
- **診断Aの確定知見**: `domain_mu_range=5.0` なら GCL 単体は学習が成功する。0.05(v1 で kl_div との矛盾緩和のため縮めた値)ではドメイン間の分離が小さすぎて学習しない。**5.0 が現在の確定値**(configs/default.yaml に反映済み)。
- 未解決: 本学習(エンコーダと同時学習)では 50k ステップで MCC 未収束。GCL 単体は学習できるのに結合系で進まない原因の切り分けが Phase A の中心課題。

## v4: GCL 負例サンプリングの自己参照バグ修正

- 単純な `randperm` による負例サンプリングでは、「負例」のうち実際は同じドメインである誤ラベルの割合が num_domains が小さいほど高い(n=2 で約50%、n=8 で約12.5%)。
- これが GCL 損失が学習しない根本原因の一つだったため、自己参照を明示的に除外するリトライループを追加(`gcl_sae/model.py` の `gcl_loss`)。
- 効果: n_domains=2 の極端ケースは劇的に改善。n=8 は依然難しい(上記)。

## v2/v3: 理論的整合性の修正 3 点

1. **tril 制約 → NOTEARS 非巡回性ペナルティ**: `tril` は学習開始時点で「インデックス順=真の因果順序」を仮定してしまい、誤った制約下で eps_hat が歪む(歪んだ後に LiNGAM をかけても手遅れ)。学習中は M を自由行列(off_diag)とし、`h(M)=tr(exp(M∘M))-h_dim` を損失に追加。因果順序の発見は学習後の LiNGAM に委ねる。
2. **アンカーサポート正則化の追加**: 理論の A5Block 条件(M の各列が一意なサポートインデックスを持つ)は Corollary 1 の成分ごと同定可能性の前提だが、実装されていなかった。exclusivity マージン損失として明示的に追加。B には対角非ゼロ条件(diagonal persistence)を追加。
3. **損失重みウォームアップ**: 学習初期は h_hat がほぼランダムで eps_hat が無意味。この状態で GCL/NOTEARS/アンカーを強くかけると誤った局所解に早期収束するため、再構成を先に収束させてから因果系損失を線形ウォームアップで導入。

## test1: LiNGAM の適用先(オラクル検証)— 重要な設計教訓

- **誤り**: eps_hat(残差ノイズ)に LiNGAM をかけていた。A1 条件により eps_t は定義上「成分間が互いに独立」であり、M による因果構造は eps に一切含まれない。実際、真の eps に LiNGAM をかけると隣接行列が全ゼロになる。
- **正しい設計**: h_hat(潜在変数そのもの)にかける。`(I-M)h_t = B h_{t-1} + eps_t ⇔ h_t = M h_t + (…)` は LiNGAM の標準形 `X = BX + e` と一致。真の h_t では因果順序 [0,1,2] が正確に復元されることを確認済み(`test1_oracle_lingam.py`)。

## v1: 初版からの修正

- `num_domains`: 4 → 8(A3 条件: rank = h_dim*k+1 = 7 以上)
- `domain_mu_range`: 0.3 → 0.05(kl_div との矛盾緩和)— **注: この判断は後に診断Aで覆り 5.0 に**
- 学習後の LiNGAM 後処理(診断機能つき)を追加

## examples/(線形 Linear IDOL、参考)

- 実LLM(pythia-160m-deduped, Qwen2.5-0.5B/7B)の活性化に線形 IDOL を適用済み。z_dim 768〜8192、最大 50M トークン。結果は `results/` に蓄積。
- dictionary_learning のバッファは**シャッフル無効化改変**が必須(時系列依存を壊さないため)。`examples/README.md` 参照。
