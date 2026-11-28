# reference/ — 先行研究の公式実装(参照用・編集しない)

比較実験のために先行研究の実装をベンダリングした場所。**中身は改変しない**
(改変すると「原実装と比較した」と言えなくなる)。呼び出し側は
`synthetic/baseline_song.py` のように importlib のファイル指定で読み込む。

## complete_3_song.py

Song et al., "LLM Interpretability with Identifiable Temporal-Instantaneous
Representation" (arXiv:2509.23323) の公式実装
`temp-inst-sae/synthetic/complete-3.py` をそのままコピーしたもの
(取得元: https://github.com/.../temp-inst-sae、ローカル展開版 2025-10-19 時点)。

> **【2026-10-16 訂正】** 下の「`examples/` は別論文の IDOL」は誤り。公式リポジトリ(https://github.com/xiangchensong/temp-inst-sae)は
> `synthetic/`(合成データ実験、このファイルの元)と `examples/`(実 LLM の実験、`linear_idol_model.py`)の 2 フォルダ構成で、
> **どちらも Song et al. の手法**。合成データの比較にはこのファイル、実データの比較には `examples/` が対応する。

**本研究が拡張しようとしている手法はこれ**。`examples/linear_idol_model.py` の
IDOL とは別物なので混同しないこと(IDOL は Song が計算コスト比較のために
引用した別論文の手法)。主な違い:

| | Song (`complete_3_song.py`) | IDOL (`examples/linear_idol_model.py`) |
|---|---|---|
| エンコーダ | `pinv(A)`(デコーダと結合、学習パラメータは A のみ) | `F_enc`/`F_dec` を独立に学習 |
| M の制約 | `tril(M, diagonal=-1)`(厳密下三角・正しい) | `tril(M, diagonal=1)`(対角を残す = 自明解 M=I の原因) |
| 損失 | recon + 1.0·mean\|eps\| + 1e-3·sum\|M\| + 1e-8·sum\|B\| | recon + l_ind·mean\|E\| + 各種 L1 |
| z | z_dim = x_dim、スパース性なし | 予測値 Zt に L1 |

このファイルはトップレベルに学習ループを持つ(`# %%` セル形式)ため、
**import すると学習が走る**。`baseline_song.py` はクラス定義部分だけを
安全に取り出すため、モジュールを実行せずソースからクラスを抽出する。
