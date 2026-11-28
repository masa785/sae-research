# 発表用に手で作った図

`paper/figures/` は `reproduce.py --export-paper` の自動生成物なので、
**手描きの図はここに置く**(あちらに置くと次の書き出しで消える)。

| ファイル | 用途 |
|---|---|
| `architecture.svg` | GCL-SAE 全体像。**論文図スタイル**(Times・白黒・破線枠)。論文/スライドの手法図に |
| `architecture.png` | 上のプレビュー(1600×900)。貼るのは SVG のほう |
| `architecture_annotated.svg` | 同じ内容の**日本語注釈版**(カラー・説明文つき)。口頭で説明する場面に |
| `architecture_annotated.png` | 上のプレビュー |
| `song_architecture.svg` | **Song et al. (2025) の線形版**。`architecture.svg` と同レイアウトで並べて比較する用 |
| `song_architecture.png` | 上のプレビュー |
| `sae_architecture.svg` | SAE 一般のアーキテクチャ。研究室向けの説明用([`../SAE入門.md`](../SAE入門.md)) |
| `sae_architecture.png` | 上のプレビュー |
| `sae_framework.svg` | 論文図「(a) SAE Framework」の再現。**元図があるので出典を明記して使うこと** |
| `sae_framework.png` | 上のプレビュー |
| `superposition.svg` | 重ね合わせと多義性、SAE がそれを解く仕組み。**研究背景のスライド用** |
| `superposition.png` | 上のプレビュー |
| `subspace_U.svg` | 射影行列 U の役割(過完備な z と因果を担う h の関係)。**研究室向けの説明用** |
| `subspace_U.png` | 上のプレビュー |

---

## architecture.svg

### PowerPoint への取り込み

1. 挿入 → 画像 → `architecture.svg`
2. 図を右クリック → **グループ解除**(「図形に変換しますか?」→ はい)
3. もう一度グループ解除すると、下表の 10 レイヤーがそれぞれ 1 グループになる
4. 各グループに「アピール」を設定すれば、そのまま段階表示になる

キャンバスは 1600 × 900(16:9)でスライドと同じ比率。

`sae_framework.svg` と同じ論文図スタイル(Times・白黒・破線枠・台形)で描いてある。
SAE 一般の図 → 本手法の図、と続けて見せると差分が伝わる構成。

### レイヤーと推奨アニメーション順

| # | id | 出すもの | 話すこと |
|---|---|---|---|
| 1 | `layer1_observation` | 観測 x_t | 見えるのはこれだけ |
| 2 | `layer2_sae_frame` | SAE の破線枠 | ここが SAE のパート |
| 3 | `layer3_encoder` | 非線形 Encoder → 過完備 z_t → TopK | **★ここを非線形にしたのが拡張点** |
| 4 | `layer4_projection` | 固定射影 U → 有効潜在座標 h_t | 過完備表現と因果座標を分離 |
| 5 | `layer5_decoder` | 非線形 Decoder → 再構成 x̂_t | 再構成損失 |
| 6 | `layer6_note_extension` | Song との差分の注記 | 線形 → 非線形。Jacobian は差分で消える |
| 7 | `layer7_causal` | 時系列因果構造 → ε_t | (I−M)h_t − B h_{t−1}。M が瞬時、B がラグ |
| 8 | `layer8_gcl` | GCL 識別器(u・正例/負例・スコア関数) | 偽物当てを解かせると同定が付いてくる |
| 9 | `layer9_loss` | 損失と内訳 | 5 項それぞれが何を担うか |

レイヤー 6(Song との差分)は独立しているので、**主結果のスライドで図を再掲するときは
6 だけ出した状態から始める**と「何を比べているのか」がすぐ伝わる。

### 図の中身が実装と対応していること

- Encoder / Decoder は 2 層 SiLU の MLP(`gcl_sae/model.py`)
- z は過完備(標準設定で `z_dim = 4 × h_dim`)、`topk=3` で疎化 → 固定行列 `U` で h に射影
- M は瞬時因果(対角なし)、B は 1 時刻ラグ。ε =(I−M)h_t − B h_{t−1}
- GCL スコアは理論形 `k1`: r = Σᵢ λᵢ(u)|εᵢ| + β(u) + α(ε)
- 負例は u をシャッフルして作る(標準設定は同ドメインを除外。理論と実装の差は limitation として開示)
- 図の h は 3 変数だが、実験は h_dim = 3 / 5 / 8 を実施

---

## song_architecture.svg（従来手法）

**`architecture.svg` と同じ位置に対応するブロックを置いてある**ので、2 枚を並べる/切り替えると
差分がそのまま読める。発表では「従来手法 → 本手法」の順に出すと拡張点が伝わる。

| ブロック | Song et al. | 本手法 |
|---|---|---|
| 上段 | **線形 A**(1 行列を enc/dec で共有、疑似逆) | **非線形 MLP**(enc/dec 独立)＋ **過完備 z** ＋ 射影 **U** |
| 下段左 | z 上の SEM | **h 上の** SEM |
| 下段右 | **ラプラス事前のみ**(識別器なし・補助変数なし) | **GCL 識別器**＋ 補助変数 **u** |
| 損失 | 3 項 | 5 項(GCL と非巡回性が増える) |

| # | id | 出すもの |
|---|---|---|
| 1 | `layer1_observation` | 観測 x_t |
| 2 | `layer2_sae_frame` | Linear Autoencoder の破線枠 |
| 3 | `layer3_encoder` | A⁺(疑似逆) |
| 4 | `layer4_latent` | 潜在変数 z_t(1 段のみ) |
| 5 | `layer5_decoder` | A(共有重み)→ x̂_t |
| 6 | `layer6_note` | 手法の特徴の注記 |
| 7 | `layer7_causal` | z 上の時系列因果構造 → ε_t |
| 8 | `layer8_noise_estimation` | ラプラス事前 → 自己共分散による同定 |
| 9 | `layer9_loss` | 損失 3 項と内訳 |

図の内容は論文 Section 4 と `synthetic/reference/complete_3_song.py` に基づく
(損失は `recon + E[|ε|] + M/B の L1`、`kl_div` という変数名で実装されているのがラプラス事前の項)。

---

## architecture_annotated.svg（日本語注釈版）

`architecture.svg` と**同じ手法を描いた別バージョン**。論文図スタイルに作り替える前の版で、
日本語の説明とカラーが入っている。用途で使い分ける:

| | 向いている場面 |
|---|---|
| `architecture.svg` | 論文の手法図、スライドの手法紹介。第三者に見せる |
| `architecture_annotated.svg` | ゼミ・研究室内で口頭説明しながら見せる。損失の意味や制約の理由まで書いてある |

| # | id | 出すもの | 話すこと |
|---|---|---|---|
| 0 | `layer0_base` | 軸ラベル・時刻ラベル | 常時表示 |
| 1 | `layer1_observation` | 観測 x | 見えるのはこれだけ |
| 2 | `layer2_encoder` | Encoder → 疎な過完備表現 z | top-k と L1 |
| 3 | `layer3_latent` | 固定射影 U → 潜在変数 h | ここに因果構造があるはず |
| 4 | `layer4_decoder` | Decoder → 再構成 | 再構成損失 |
| 5 | `layer5_causal` | M(瞬時)と B(時間ラグ)+ 構造制約 | **縦が M、横が B** |
| 6 | `layer6_epsilon` | ノイズ ε の取り出し | ε =(I−M)h_t − B h_{t−1} |
| 7 | `layer7_domain` | ドメイン変数 u | ドメインごとに ε の分散が変わる |
| 8 | `layer8_gcl` | GCL スコアラー + 正例/負例 | これが同定可能性を担保する |
| 9 | `layer9_diff_vs_song` | Song との差分オーバーレイ | 拡張したのは Encoder/Decoder |

**時間軸を横に取っている**のがこちらの特徴で、M(同時刻内=縦)と B(時刻をまたぐ=横)が
視覚的に分離される。因果構造の説明にはこちらの方が直感的。

---

## sae_architecture.svg

SAE そのものの説明用(本研究の手法ではない)。取り込み手順は上と同じ。

| # | id | 出すもの | 話すこと |
|---|---|---|---|
| 0 | `layer0_base` | 仕切り線 | 常時表示 |
| 1 | `layer1_llm` | LLM と活性化の取り出し | LLM は凍結。特定層の活性化だけ集める |
| 2 | `layer2_input` | 入力 x | 密で多義的。d = 768 |
| 3 | `layer3_encoder` | Encoder | W_enc + ReLU |
| 4 | `layer4_features` | 疎な特徴 f | n ≫ d の過完備。数十個だけ発火 |
| 5 | `layer5_decoder` | Decoder | W_dec。列は単位ベクトル |
| 6 | `layer6_recon` | 再構成 x̂ | |
| 7 | `layer7_loss` | 損失 | 再構成 + スパース性 |
| 8 | `layer8_dictionary` | 辞書としての解釈 + 限界 | x̂ = Σ fᵢdᵢ。dᵢ が「特徴の方向」 |

レイヤー 8 の右下(SAE の限界 3 点)が本研究への導入になる。
GCL-SAE の図(`architecture.svg`)へ繋げるならここから。

---

## superposition.svg（研究背景用）

「なぜ SAE が必要か」を 3 コマで説明する図。**中間発表の背景スライド**で使う想定。

| # | id | 出すもの | 話すこと |
|---|---|---|---|
| 1 | `layer1_directions` | 2 次元平面に 5 本の概念ベクトル | 概念は**ニューロンの軸ではなく方向**に割り当てられる(重ね合わせ) |
| 2 | `layer2_polysemantic` | ニューロン 1 が拾う成分の棒グラフ | **1 つのニューロンが複数の概念に反応**する = 多義性 |
| 3 | `layer3_sae` | 過完備な疎ベクトル | SAE で広い空間へ展開し **1 特徴 1 概念**に分離 |

**2 次元に 5 本描いてあるのが肝**。厳密に直交なベクトルは 2 次元に 2 本しか置けないが、
「ほぼ直交」でよければ多く詰め込める ── これが重ね合わせの本質で、
「なぜ 768 次元で数万の概念を扱えるのか」の答えになる。

数値(0.80 / 0.50 / 0.04 …)は説明用の**架空の値**。実測ではない。

---

## sae_framework.svg

`docs/Screenshot 2026-08-07 at 1.53.18.png`(論文中の "(a) SAE Framework")をベクタで再現したもの。
LLM 本体 → z → W_enc → 活性化関数 → h(z) → W_dec → ẑ と、損失の内訳
(Reconstruction / Sparsity)を 1 枚に収めた構成。

| # | id | 出すもの |
|---|---|---|
| 1 | `layer1_llm` | LLM 本体(Transformer Block・埋め込み・Token) |
| 2 | `layer2_input_z` | 入力 z |
| 3 | `layer3_sae_frame` | Sparse Autoencoder の破線枠 |
| 4 | `layer4_encoder` | W_enc と中間ベクトル |
| 5 | `layer5_activation` | 活性化関数 |
| 6 | `layer6_hz` | 疎な特徴 h(z) |
| 7 | `layer7_decoder` | W_dec と出力 ẑ |
| 8 | `layer8_loss` | 損失関数と内訳 |
| 9 | `layer9_caption` | キャプション |

**2 つの注意**

- **元図は他者の論文の図なので、発表で使うなら出典を明記する**(再現であっても同じ)
- 元図は台形が「入力側が広く中間が狭い」ボトルネック型に描かれているが、
  **SAE は本来 n ≫ d で中間の方が広い**。再現なのでそのまま写してあるが、
  自分の言葉で説明する図には `sae_architecture.svg` の方が正確

---

## subspace_U.svg（U の説明用）

「$U$ って結局なに?」に答える図。**$z$ と $h$ の関係が腑に落ちていない相手**に見せる想定で、
`定式化.md` §2.1（$z_t = U h_t$、$U^\top U = I_m$）を絵にしたもの。

| # | id | 出すもの | 話すこと |
|---|---|---|---|
| 0 | `layer0_base` | タイトルとパネル見出し | 常時表示 |
| 1 | `layer1_space` | n 本の軸（過完備空間） | 器は n 次元だが、これは座標系の本数にすぎない |
| 2 | `layer2_plane` | 傾いた m 次元平面 + 平面上の格子 | 情報はこの平面の上にしかない |
| 3 | `layer3_basis` | 基底 u₁, u₂ = U の列 | U は「平面の向き」を決める行列 |
| 4 | `layer4_point` | 点 z + 平面外の成分 = 0 | z はこの平面から出られない |
| 5 | `layer5_coords` | 右パネル: 平面上の座標 h | 同じ点を m 個の数で書いたもの |
| 6 | `layer6_map` | Uᵀ で射影 / U で持ち上げ | 可逆。情報は失われない |
| 7 | `layer7_notes` | 誤解しやすい 3 点 | 下記 |

**下段の 3 点が図の主眼**。順に「U は情報を増やさない（等長埋め込み）」「疎性を作るのは U では
なく Encoder の TopK」「因果 M・B は n 次元ではなく m 次元の上で定義する」。
$U$ を「過完備にする装置」と誤解されやすいので、そこを潰すために置いてある。

**この図に描いていない前提**（口頭で補うか、限界スライドに回す）:

- 合成データ実験では $U$ を**学習しておらず**、データ生成に使ったものと同じ行列をモデルに
  与えている（`train.py` の `U` が `generate_synthetic_data` とモデルの両方に渡る）。
  実データでは $U$ は未知 → 今後の課題。
- 「真の自由度がちょうど m 次元の**線形**部分空間に収まる」というのは強い仮定で、
  実 LLM の活性化で成り立つかは未検証（曲がった多様体かもしれない）。

---

### 描き替えるときの注意

- 矢印の頭は `<marker>` ではなく **三角形の `<path>` で直接描いてある**。
  PowerPoint のグループ解除で marker が落ちる事故を避けるため。
- ハット記号(x̂)は結合文字だと環境によって分離するので、`<tspan>` で `^` を上に置いている。
