# examples/CLAUDE.md — 線形ベースライン(Linear IDOL)

線形因果表現学習のベースライン実装と、実LLM(pythia-160m, Qwen2.5)の活性化抽出。
**成熟済み・当面触らない領域。** ユーザーから明示的な指示がない限り、このディレクトリの
コードは変更しない。概要・実行方法は [`README.md`](README.md) を参照。

## 重要な知見(触る場合に壊さないこと)

- `submodule_dl/` はベンダリングした外部ライブラリ [`dictionary_learning`](https://github.com/saprmarks/dictionary_learning/tree/main) で、
  **バッファのシャッフルを無効化する改変が入っている**(`submodule_dl/dictionary_learning/buffer.py`)。
  デフォルト実装は活性化データをシャッフルして時間依存性を壊すため、この改変を元に戻さないこと。
  詳細は `README.md` の "Special Notes on Submodule" を参照。

## 作法

- 実行環境は `venv/`(examples 専用の古い環境)。ルートの `.venv` とは別。
- サブモジュール更新時は改変が保持されているか必ず確認する。
