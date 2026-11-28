# synthetic/CLAUDE.md — GCL-SAE 合成データ検証

正式エントリポイントは `train.py` + `configs/*.yaml`。実装本体は `gcl_sae/` パッケージ。
概要・実行方法・評価指標は [`README.md`](README.md) を参照。ここには Claude Code が
コードを変更・実行する際に守るべき規則だけを書く。

## よく使うコマンド

```bash
../.venv/bin/python train.py --config configs/default.yaml                  # 本実験(wandb online)
../.venv/bin/python train.py --config configs/default.yaml \
    --total-steps 500 --wandb-mode disabled                                  # 動作確認
../.venv/bin/python test5.py                                                 # GCL単体の収束診断
```

結果は `../results/synthetic/<timestamp>_<tag>/`(config.yaml / history.jsonl /
metrics.json / 図 / model.pt)と wandb project `overcomplete-temporal-causal-gcl-sae`
の両方に残る。

## 重要な知見(コード変更時に壊さないこと)

- **論文プロトコルは `configs/paper_min_delta.yaml`**(scaleonly・length=5 burn-in・
  gcl_score_form: k1・anchor 係数0)。理論改訂(2026-07-19)と厳密に整合する唯一の設定。
- **`gcl_score_form: "k1"` が理論形**(r = Σλ_i(u)|ε_i| + β(u) + α(ε))。"v4" は旧形で
  最適logitを表現できないが、default.yaml の再現用に残す。k1 用の追加モジュールは
  `gcl_score_form=="k1"` のときのみ構築される(v4 パスの乱数消費順序を壊さないため。
  この条件分岐を外さないこと)。
- **原論文の真値 (M,B) は A8(構造最小性)に違反する**(M32 が B に吸収可能で
  サポート総数同数)。論文プロトコルは `true_matrix_variant: "a8_fixed"`
  (B の 0.6 エッジを h3→h1 に移動、A8 成立検証済み)を使う。"paper" は v4 再現用。
  train.py 起動時に A8 / SV チェックが走り metrics.json に記録される。

- **GCL 係数は 0 の期間を作ってはいけない**(2026-07-21)。warmup で係数 0 の間、GCL
  スコアラーには weight_decay の勾配しか流れずパラメータが 0 に潰れ、`u_embedding=0` だと
  正例と負例のスコア経路が同一になって勾配が完全に打ち消すゼロ勾配停留点に固着する。
  一度落ちると係数を上げても回復しない。`paper_min_delta.yaml` は warmup を撤廃済み。
  **`gcl_loss` が ln(4)=1.3863 に張り付いていたら GCL は完全未学習**。実験のたび確認する
  (1.32〜1.36 程度なら学習しており、寄与も出る)。
- **LiNGAM は「VAR 残差」に適用する**(2026-07-26 修正)。適用先は 3 択あり、正しいのは
  真ん中だけ:
  - `eps_hat`((I-M)h_t - B h_{t-1}) → **誤り**。A1 より独立ノイズで因果構造を含まない。
  - `h_t - B_var h_{t-1}`(B_var = VAR 係数、h_hat から最小二乗で推定)→ **正しい**。
    r = M r + eps の形になり LiNGAM の標準形と一致する。
  - `h_hat` そのもの → **誤り**。「ノイズ」B h_{t-1} + eps の成分間が従属
    (現行プロトコルで相関 0.52〜0.73)で仮定違反。オラクルで causal_order を誤る。
  `test1_oracle_lingam.py` が h_hat 直接で成功していたのは length=1 で h_0 が独立に
  近かったためで、burn-in(length=5)導入後は前提が崩れている(同テストは要更新)。
  修正後は LiNGAM ベース置換が MCC ベース置換と 4/5 seeds で完全一致する
  = **真の h を使わずに正しいラベル付けが復元できる**(Phase C に効く)。
- **`domain_mu_range: 5.0`(configs/default.yaml)は構造復元には有害と判明**(2026-07-19 診断1)。判別器損失は下がるがノイズが力学信号を圧倒する。1.0 前後が良い。default.yaml は v4 再現用としてそのまま残しており、再設計 config は Phase A タスク1で作る。
- **現行のデータ生成デフォルトには設計欠陥がある**(全成分共有ドメインパラメータ= A3ランク違反、h_0 の分散不足= B 識別不能)。`generate_synthetic_data` の `domain_mu`/`domain_scale`/`h0_scale` 引数で回避可能。詳細は `../docs/RESEARCH_LOG.md` の 2026-07-19 診断1 エントリ。
- **GCL の負例は周辺分布 p(u) から引く**(2026-08-02 訂正。旧記述「自己参照(同ドメイン)除外が必須」は
  **理論的に逆だった**)。GCL は正例 p(ε,u) と負例 p(ε)p(u) を判別するもので、BCE の最適 logit は
  log[p(ε|u)/p(ε)]。負例の u は ε と独立に周辺分布から引かれている必要があり、**素の randperm が
  まさにそれ**(実測 KL = 0.0000)。同ドメインを除外すると p(u′|u′≠u) から引くことになり、
  **積分布から log(K/(K−1)) だけずれる**(K=2 で 0.69、K=8 で 0.13 nats。`test_negative_sampling.py` で
  実測が理論値と一致)。**randperm で偶然生じる同ドメインペア(率 1/K)は誤りではなく積分布が
  要求するもの**で、v4 の「修正」はそれを誤ラベルとみなした概念的な誤り。
  なお**性能差は検出できていない**(tanh 混合の 50k × 10 seeds で p=0.73、有意にするには片群 75 seeds 必要)。
  **ただし標準プロトコルは除外あり(`gcl_neg_resample: true`)のまま維持する**(2026-08-04 決定)。
  可逆MLP混合で切り替えを試すと動作範囲の上限が 1−R² 42.68% → 28.07% に縮み、28.07% では
  SHD=0 が 6/10 → 0/10 に悪化する(p=0.012)。**サンプラーの効きは条件依存**で、除外は hard negative
  mining に相当し、バイアスより勾配信号の強さが勝っていると解釈する。理論と実装のこの差は
  limitation として開示する(定量は `../docs/papers/非線形モデルにおける同定可能性.md` の注意3、
  `../docs/papers/定式化.md` の 5.3)。`gcl_mislabel_rate` で誤ラベル率を明示的に振れる
  (0 では乱数を消費しないので既存ランは不変。1/K が積分布に相当)。
- **topk は h_dim より大きくする(標準は 2 h_dim)**(2026-10-06)。topk = h_dim では h = Uᵀ z を作る部分行列に余裕が
  なく、h_dim = 6 で構造の復元が段差状に落ちる(F1 0.738)。topk 12 で 0.948 に戻る(`run_h6_ablation.sh`)。
  範囲は h_dim ≤ topk ≤ z_dim。既存の pmd_h*_nl28 系の config は topk = h_dim のまま(過去の結果の再現用)。
- `train.py` の乱数消費順序(set_seed → A → U → モデル初期化 → ループ)は再現性のため変更しない。
- **`target_coeffs.innovation`(A2 の革新性の罰則、ε_t と h_{t-1} の相関の二乗)は既定 0 で使わない**(2026-09-29)。
  実データの退化解を塞ぐ目的で入れたが効かず、合成データでは係数 1 でも F1 が 0.948 → 0.874(p=0.013)に落ちた
  (MCC は不変)。「真の解で母集団上ゼロなので無害」という見込みは学習では成り立たなかった。係数 0 なら計算経路は
  従来と同一(seed 44 の引き直しがビット単位で一致)。

## 既知の未解決問題

- Phase A 診断1で未収束の根本原因はデータ生成設計と確定。残タスク(データ生成再設計、anchor 損失の再検討、kl 縮小バイアス対策など)は `../docs/RESEARCH_PLAN.md` の Phase A 改訂版を参照。

## 作法

- 実験コードの変更は `gcl_sae/` パッケージへ。
- `legacy/` は**編集・実行しない**(経緯は `legacy/README.md`)。このルールは
  `.claude/settings.json` の hook でも強制している。
- 新しいハイパラ設定は `configs/` に YAML として追加し、ハードコードに戻さない。
