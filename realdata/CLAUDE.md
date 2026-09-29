# realdata/CLAUDE.md — Phase C 実データ(LLM 活性化)

実 LLM の活性化に GCL-SAE を適用するための領域。現在は補助変数 u の設計段階。
`examples/`(Linear IDOL)とは独立に書いている。

## よく使うコマンド

```bash
../.venv/bin/python extract_activations.py --tag minipile_L8_max1024          # mini_pile 全文書を抽出
../.venv/bin/python extract_activations.py --limit-docs 5 --tag smoke         # 動作確認
```

出力は `../results/realdata/<timestamp>_<tag>/`(`acts.npy` / `meta.npz` / `docs.json` / `config.json`)。
読み込みは `extract_activations.load_run(run_dir)`(`acts` は memmap)。

## 重要な知見(コード変更時に壊さないこと)

- **`examples/` の ActivationBuffer を抽出に使わない**(2026-09-13 に全コードを確認)。
  (1) ジェネレータがテキストしか返さず `pile_set_name` も文書境界も失われる、
  (2) `ctx_len=64` で各文書が先頭 64 トークンに打ち切られる、
  (3) 別々に LLM に通した文書を 1 本に連結してから窓を切るため、窓の約 3 割が文書境界をまたぐ
  (文書 B の先頭は文書 A の文脈を持たないのに A の末尾 → B の先頭という遷移を学習する)。
- **時間窓は必ず同一文書の中で切る**。`meta.npz` の `doc_id` / `pos` で判定する。
- 各文書は 1 コンテキストとして `--max-tokens-per-doc` で打ち切り、**超過分は捨てる(分割しない)**。
  分割すると 2 つ目以降のチャンクの先頭が文脈を持たなくなるため。
- 抽出時に hook 出力と `hidden_states[layer + 1]` の一致を検査している。
  `hidden_states[0]` は埋め込みなので block `layer` の出力は `layer + 1` 番目。最終層は final layer norm が
  かかっているため検査をスキップする。
- 保存は float16。pythia-160m layer 8 の最大絶対値は 300 前後で、float16 の範囲に十分収まる
  (CPU で再計算した値との相対誤差は 2e-4 程度)。

## 補助変数 u の判定(2026-09-29。壊さないこと)

- **`gcl_loss` の ln4 からの差だけで u を選ばない**。GCL は**エンコーダが u を自分の h に書き込む**ことで
  最小化できる(退化解)。9/28 はこの基準で src_x_pos を採用し、撤回した。
  判定は必ず `screen_gcl.py` の 4 指標を**対照(`--matched-control`)と並べて**読む:
  gap / ε̂ 自己相関の**文書内成分**と**オフセット成分** / **学習済み h_{t-1} からのプローブ(`h_probe`)**。
- **`check_a4.py`(PCA-5 のプローブ)は u を棄却できても合格させられない**。x_t の決定的関数すら
  65% しか当てられず、しかも推定が条件付けるのはモデル自身の h。A4 の検査は `h_probe` で行う。
- **採用中の u は `sentpos_x_linepos`**(直前の文末記号・改行からの距離の積、18 ドメイン)。
  `distance_since()` は**位置 t より前しか見ない**ことが A4 の要件そのもの。現在トークンを見る u
  (例: `syntax`)は ε_t の関数になり A4 に反する。
- **`--center-by-u` は使わない**。u ごとに違うベクトル μ_u を入力から引くので、**入力に u を書き込む**。
  weight decay 0 で、データと無関係な対照の u が中心化なしでは gap +0.011 / h_{t-1} から 0.147(最頻率 0.145)なのに、
  中心化すると gap +1.002 / 0.520 になる。既定の weight decay 6e-4 では学習が潰れる(再構成が step 0 から
  下がらず gcl が ln4 に張り付く)ので漏れが見えない。**9/28 の中心化ありの結果はすべてこの漏れを含む**。
- **u は位置も動かす**(sentpos_x_linepos で全 18 ドメインの |平均|/スケールが標本誤差の 3 倍超、加重平均 0.223、
  最大は文頭)。A2 はスケール変調のみ許すが、**漏れを起こさずに除く方法はまだ無い**。
- **MPS では同一 seed でも結果が再現しない**(gap が実行ごとに最大 0.07)。3 seeds 未満の比較、
  gap 0.1 未満の差は読まない。
- `screen_lag.py` の u は `--u` で指定する(既定 `sentpos_x_linepos`)。学習途中の ε̂ 自己相関と
  `h_probe` を追う ── 3000 steps での判定が収束後も持つとは限らない(40k では退化が進んだ)。
