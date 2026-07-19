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

- **LiNGAM は h_hat に適用する。eps_hat には適用しない**(A1条件により eps は独立ノイズで因果構造を含まない。`test1_oracle_lingam.py` で確認済み)。
- **`domain_mu_range: 5.0`(configs/default.yaml)は構造復元には有害と判明**(2026-07-19 診断1)。判別器損失は下がるがノイズが力学信号を圧倒する。1.0 前後が良い。default.yaml は v4 再現用としてそのまま残しており、再設計 config は Phase A タスク1で作る。
- **現行のデータ生成デフォルトには設計欠陥がある**(全成分共有ドメインパラメータ= A3ランク違反、h_0 の分散不足= B 識別不能)。`generate_synthetic_data` の `domain_mu`/`domain_scale`/`h0_scale` 引数で回避可能。詳細は `../docs/RESEARCH_LOG.md` の 2026-07-19 診断1 エントリ。
- **GCL の負例サンプリングは自己参照(同ドメイン)除外が必須**(v4 修正。`gcl_sae/model.py` の `gcl_loss`)。
- `train.py` の乱数消費順序(set_seed → A → U → モデル初期化 → ループ)は再現性のため変更しない。

## 既知の未解決問題

- Phase A 診断1で未収束の根本原因はデータ生成設計と確定。残タスク(データ生成再設計、anchor 損失の再検討、kl 縮小バイアス対策など)は `../docs/RESEARCH_PLAN.md` の Phase A 改訂版を参照。

## 作法

- 実験コードの変更は `gcl_sae/` パッケージへ。
- `legacy/` は**編集・実行しない**(経緯は `legacy/README.md`)。このルールは
  `.claude/settings.json` の hook でも強制している。
- 新しいハイパラ設定は `configs/` に YAML として追加し、ハードコードに戻さない。
