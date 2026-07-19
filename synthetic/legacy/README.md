# legacy/ — GCL-SAE 旧バージョン置き場

正式版は `synthetic/gcl_sae/` パッケージ + `synthetic/train.py`(旧 `synthetic_gcl_v4_negsampling_fixed.py` 相当)。
このディレクトリのファイルは開発経緯の保全用であり、**実行・メンテナンス対象外**。

## バージョン変遷

| ファイル | fix_version | 内容 |
|---|---|---|
| `scratch.py` | — | 最初期の線形版の実験スクリプト(2025/10頃) |
| `complete-3.py` | — | 旧・線形版の同定可能性検証(旧 README が参照していたもの) |
| `synthetic_gcl.py` | (なし) | GCL-SAE 初版。num_domains=4、tril 制約 |
| `synthetic_gcl_fixed.py` | `immediate_v1` | v1: num_domains 4→8(A3条件対応)、domain_mu_range 0.3→0.05、LiNGAM後処理追加 |
| `synthetic_gcl_fixed2.py` | `immediate_v1` | v1 の作業コピー |
| `synthetic_gcl_v3_fixed.py` | `v2_notears_anchor_warmup` | v2/v3: tril→NOTEARS非巡回性制約、アンカーサポート正則化(A5Block)、損失重みウォームアップ |
| `3.py` | `v2_notears_anchor_warmup` | v3 とほぼ同一の作業コピー |
| `synthetic_gcl_v4_negsampling_fixed.py` | v4 | GCL負例サンプリングの自己参照除外バグ修正。パッケージ化直前の最終単一ファイル版 |

## 実行したい場合

旧版は同階層の `utils.py` を import しているため、`synthetic/` 直下にコピーして戻すか、
`PYTHONPATH=.. python legacy/<file>.py` のように synthetic/ をパスに含めて実行する。
ただし wandb project へ旧タグでログが混ざるため、検証目的以外での実行は非推奨。
