# CLAUDE.md
GCL-SAE(SAE × 因果表現学習)の研究リポジトリ。

**現在のゴール**: **卒業論文の完成**　卒論完成後の方針は改めてその時点で協議する。
スケジュールと Phase ごとの期限は [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md) を正とする。

## リポジトリ地図
- `synthetic/` — **本命の非線形 GCL-SAE**(合成データ検証)。詳細ルールは [`synthetic/CLAUDE.md`](synthetic/CLAUDE.md)。
- `examples/` — 線形ベースライン Linear IDOL と実LLM(pythia-160m, Qwen2.5)活性化抽出。成熟済みで当面触らない。詳細ルールは [`examples/CLAUDE.md`](examples/CLAUDE.md)。
- `realdata/` — Phase C の実データ(LLM 活性化)側。文書ラベル付きの活性化抽出と補助変数 u の設計。詳細ルールは [`realdata/CLAUDE.md`](realdata/CLAUDE.md)。
- `docs/RESEARCH_LOG.md` — 研究上の知見・失敗の記録。**実験で新しい知見が出たらここに追記する**。
- `docs/RESEARCH_PLAN.md` — Phase A〜D のマイルストーン。

Claude Code はサブディレクトリで作業する際、そのディレクトリの `CLAUDE.md` を自動で追加読み込みする。
`synthetic/` や `examples/` 配下を触るときは必ずそちらも読むこと。
ルートのこのファイルには複数ディレクトリにまたがる方針だけを置き、各領域固有のルール
(実装上の注意・既知の課題・作法)はサブディレクトリ側の `CLAUDE.md` に書く。

## 実行環境
- ルートの `.venv`(uv 管理、Python 3.14)を全サブディレクトリ共通で使う: `../.venv/bin/python`。
  torch / lingam / wandb / pyyaml すべて入っているのはこの環境だけ。
- `.venv-cpu` は lingam 無し、`venv/` は `examples/` 用の古い環境。

## 作法
- 日本語で会話する（句読点は「，」「．」を使用する）
- 結論ファーストで、摘すべきことは率直に指摘する
- 論理的な会話をするよう努める
- 分からないことを適当に答えることは禁止する。その場合は、該当箇所を調べてから的確に回答する
- 前提が曖昧なら、勝手に埋めずに確認質問をする
- 出力するもの全てにおいて要点を抑えてわかりやすく簡潔な文章を心掛ける（冗長な文章は禁止）
- 説明に要する言葉・表現においては標準の用語を使用すること（独自のものを使用するのは禁止）
- 文章だけでなく表も上手く活用して分かりやすく伝えることを意識する
- コミットメッセージは変更内容がわかる形で書く(従来の連番形式は廃止)

### 実験記録の書き方
実験ログの**正は Obsidian vault** `~/Documents/Obsidian_me/研究/実験ログ/`(索引ノート`実験ログ.md`)。
**1 実験 1 ノート**で、**課題点(背景)・目的 → 手順 → 結果 → 考察** の4節を必ずこの順で書く。
前提を共有していない第三者(半年後の自分・共著者・査読者)が読んで再現・追試できることが基準で、「前回の続き」のような文脈依存の書き方をしない。
手順にはconfig ファイル名・変更パラメータ・seed 数・ステップ数・比較対象を、結果には実測値と出力ディレクトリ名を必ず残す。悪化した指標・外れた予測も省かない。
この5節構成は `docs/RESEARCH_LOG.md` と `docs/report/` の進捗レポートにも適用する。
記入例・frontmatter・リンク規約は 今までの実験ログを参照。（`~/Documents/Obsidian_me/研究/実験ログ/`）

## Claude Code 構成
プロジェクト設定は `.claude/` に置く:
- `.claude/settings.json` — hooks(例: `synthetic/legacy/` への書き込みガード)
- `.claude/skills/` — 定型作業(実験実行・研究ログ追記など)の手順化
- `.claude/commands/` — スラッシュコマンド
- `.claude/agents/` — サブエージェント定義

### エージェントの使い分け
- `advisor`(助教) — **どの問いを立てるか・何を優先するか・いつ次に進むか**を一緒に決める。
  相談内容をまず「確定/仮説/未検証」に切り分け、次の一手を作業量つきで返す。迷ったらまずここ。
- `critical-researcher` — 固まった主張・結果の解釈を叩く。別解釈と反証条件を洗い出す。
- `idea-researcher` — 方向性の選択肢を広げる。行き詰まった実験の別ルートを複数案出す。
- `experimental-researcher` / `literature-researcher` — 実験設計、先行研究と新規性の裏取り。
- `/seminar <議題>` — 上記のうち advisor 以外の 4 人を起動し、相互批判つきで議論させる。