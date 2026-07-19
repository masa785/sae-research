# synthetic/ — GCL-SAE 合成データ実験

Sparse Autoencoder と因果表現学習の融合アーキテクチャ **GCL-SAE**
(Generalized Contrastive Learning + SAE) を、真の因果構造が既知の合成データで
検証するためのコード。Song et al. (NeurIPS 2025) の線形因果表現学習フレームワークの
非線形拡張にあたる。

モデル: `(I - M) h_t = B h_{t-1} + eps_t` に従う潜在時系列を、
非線形 MLP エンコーダ + Top-K スパース化 (overcomplete z) + 固定直交射影 U で復元し、
GCL(マルチドメイン対比学習)・NOTEARS 非巡回性制約・アンカーサポート正則化
(A5Block 条件)で瞬時因果 M と時間遅れ因果 B を同定する。

## 構成

```
synthetic/
├── train.py               # 学習エントリポイント(正式版)
├── configs/
│   ├── default.yaml       # デフォルト設定(旧 v4 と同値)
│   └── long_150k.yaml     # 150k ステップの長時間学習
├── gcl_sae/               # パッケージ本体
│   ├── data.py            # 合成データ生成
│   ├── model.py           # OvercompleteTemporalCausalGCLSAE
│   ├── losses.py          # NOTEARS / アンカー / ウォームアップスケジューラ
│   ├── postprocess.py     # 学習後の DirectLiNGAM 因果順序推定
│   └── config.py          # dataclass + YAML 設定
├── utils.py               # set_seed, compute_mcc, create_matrix_figure 等
├── test1_oracle_lingam.py # オラクル検証(LiNGAM は eps でなく h に適用すべきことの確認)
├── test5.py               # GCL 単体の num_domains × steps スイープ診断
└── legacy/                # 旧バージョン(実行対象外、legacy/README.md 参照)
```

## セットアップ

リポジトリルートの `.venv`(uv 管理、torch/lingam/wandb/pyyaml 入り)を使う:

```bash
cd <repo-root>
uv sync
```

## 実行

```bash
cd synthetic
../.venv/bin/python train.py --config configs/default.yaml
```

よく使うオプション:

```bash
# シードとステップ数を変えて実行
../.venv/bin/python train.py --config configs/default.yaml --seed 45 --total-steps 150000 --tag long_seed45

# wandb なしの動作確認(短縮ラン)
../.venv/bin/python train.py --config configs/default.yaml --total-steps 500 --wandb-mode disabled

# LiNGAM 後処理をスキップ
../.venv/bin/python train.py --config configs/default.yaml --no-postprocess
```

結果は wandb (project: `overcomplete-temporal-causal-gcl-sae`) に加えて
`<repo-root>/results/synthetic/<timestamp>_<tag>/` に保存される:
`config.yaml`(解決済み設定)、`history.jsonl`(log_interval ごとの loss/MCC/B_err/M_err)、
`metrics.json`(最終指標 + LiNGAM 後処理診断)、行列ヒートマップ PNG、`model.pt`。

## 評価指標

- **MCC**: 真の h と推定 h_hat の Hungarian マッチング後平均相関(目標 ≥ 0.9)
- **B_err / M_err**: 置換補正後の因果行列の L1 誤差
- **eps 独立性診断**: 推定残差の平均絶対相関(< 0.15 で LiNGAM 後処理が信頼可能)

## 診断テスト

```bash
../.venv/bin/python test1_oracle_lingam.py   # LiNGAM 適用先の妥当性(オラクル)
../.venv/bin/python test5.py                 # GCL 単体の収束性スイープ
```

## 既知の課題

`num_domains=8`(A3条件の要請)で GCL の最適化が難しく、50k ステップでは
MCC が未収束。詳細は `docs/RESEARCH_LOG.md` と `docs/RESEARCH_PLAN.md` の Phase A を参照。
