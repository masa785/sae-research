# GCL-SAE: Sparse Autoencoder × 因果表現学習

Sparse Autoencoder (SAE) と因果表現学習 (Causal Representation Learning) を融合した
解釈可能性研究。Song et al. (NeurIPS 2025) の線形因果表現学習フレームワークを
非線形設定へ拡張し、新規アーキテクチャ **GCL-SAE**
(Generalized Contrastive Learning + Sparse Autoencoder) を提案・実装する。

潜在時系列は `(I - M) h_t = B h_{t-1} + eps_t`(M: 瞬時因果、B: 時間遅れ因果)に従い、
非線形観測から overcomplete なスパース表現を介して M・B を同定する。

## ディレクトリ構成

| パス | 内容 |
|---|---|
| `synthetic/` | **本命**: 非線形 GCL-SAE の合成データ実験(詳細は `synthetic/README.md`) |
| `examples/` | 線形ベースライン (Linear IDOL) と実LLM活性化からの特徴抽出(`examples/README.md`) |
| `results/` | 実験結果(`results/synthetic/` は train.py が自動生成) |
| `docs/` | 研究ログ (`RESEARCH_LOG.md`)・研究計画 (`RESEARCH_PLAN.md`) |
| `wandb/` | Weights & Biases ローカルログ |

## セットアップ

uv で管理している。ルートの `.venv` が主環境(torch / lingam / wandb / pyyaml 入り):

```bash
uv sync
```

Windows/CUDA での実行は `WINDOWS_CUDA.md` を参照。

## クイックスタート(合成実験)

```bash
cd synthetic
../.venv/bin/python train.py --config configs/default.yaml
```
