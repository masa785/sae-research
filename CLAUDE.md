# CLAUDE.md

GCL-SAE(SAE × 因果表現学習)の研究リポジトリ。Song et al. (NeurIPS 2025) の
線形因果表現学習の非線形拡張。ゴールは国際会議への論文投稿。

## リポジトリ地図

- `synthetic/` — **本命の非線形 GCL-SAE**(合成データ検証)。正式エントリポイントは `synthetic/train.py` + `synthetic/configs/*.yaml`。実装本体は `synthetic/gcl_sae/` パッケージ。
- `synthetic/legacy/` — 旧バージョン置き場。**編集・実行しない**(経緯は `legacy/README.md`)。
- `examples/` — 線形ベースライン Linear IDOL と実LLM(pythia-160m, Qwen2.5)活性化抽出。成熟済みで当面触らない。`examples/submodule_dl/` はベンダリングした外部ライブラリ(バッファのシャッフル無効化改変あり、`examples/README.md` 参照)。
- `docs/RESEARCH_LOG.md` — 研究上の知見・失敗の記録。**実験で新しい知見が出たらここに追記する**。
- `docs/RESEARCH_PLAN.md` — Phase A〜D のマイルストーン。

## 実行環境

- ルートの `.venv`(uv 管理、Python 3.14)を使う: `../.venv/bin/python`。torch / lingam / wandb / pyyaml すべて入っているのはこの環境だけ。
- `.venv-cpu` は lingam 無し、`venv/` は examples 用の古い環境。

## よく使うコマンド

```bash
cd synthetic
../.venv/bin/python train.py --config configs/default.yaml                  # 本実験(wandb online)
../.venv/bin/python train.py --config configs/default.yaml \
    --total-steps 500 --wandb-mode disabled                                  # 動作確認
../.venv/bin/python test5.py                                                 # GCL単体の収束診断
```

結果は `results/synthetic/<timestamp>_<tag>/`(config.yaml / history.jsonl / metrics.json / 図 / model.pt)と wandb project `overcomplete-temporal-causal-gcl-sae` の両方に残る。

## 重要な知見(コード変更時に壊さないこと)

- **LiNGAM は h_hat に適用する。eps_hat には適用しない**(A1条件により eps は独立ノイズで因果構造を含まない。`test1_oracle_lingam.py` で確認済み)。
- **`domain_mu_range: 5.0` は意図的**。診断A(mu_range スイープ)で 5.0 でないと GCL が学習しないことを確認済み。旧コメントの 0.05 は失効。
- **GCL の負例サンプリングは自己参照(同ドメイン)除外が必須**(v4 修正。`model.py` の gcl_loss)。
- `train.py` の乱数消費順序(set_seed → A → U → モデル初期化 → ループ)は再現性のため変更しない。

## 既知の未解決問題

- `num_domains=8`(A3条件の要請)で GCL の最適化が難しく、50k ステップで MCC 未収束。Phase A(`docs/RESEARCH_PLAN.md`)で診断中。

## 作法

- 実験コードの変更は `gcl_sae/` パッケージへ。legacy へは手を入れない。
- 新しいハイパラ設定は `synthetic/configs/` に YAML として追加し、ハードコードに戻さない。
- コミットメッセージは変更内容がわかる形で書く(従来の連番形式は廃止)。
