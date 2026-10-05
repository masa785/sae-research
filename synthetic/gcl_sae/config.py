"""ハイパーパラメータ設定: dataclass + YAML 読込。

省略されたキーはデフォルト値(= v4 の値)を継承する。
dict 型のフィールド(target_coeffs 等)はキー単位でマージする。
"""

from dataclasses import dataclass, field, asdict, fields

import yaml


class _StrictLoader(yaml.SafeLoader):
    """重複キーを黙って後勝ちにせずエラーにする YAML ローダ。

    素の safe_load は同じキーが2度現れると後者で上書きする。既存 config に
    `target_coeffs:` ブロックを追記して派生 config を作ると、ブロックごと
    差し替わって anchor 係数などが黙ってデフォルトに戻る事故が起きた
    (2026-07-21)。設定の取り違えは実験結果の解釈を丸ごと壊すので落とす。
    """


def _no_duplicate_keys(loader, node, deep=False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise ValueError(f"YAML に重複キーがあります: {key!r} ({node.start_mark})")
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicate_keys
)


def _default_target_coeffs():
    return {
        "kl_div": 0.1,       # 1.0 -> 0.1 (ドメイン依存平均との衝突緩和、v1から継続)
        "M_sparsity": 1e-5,
        "B_sparsity": 1e-8,
        "z_sparsity": 1e-4,
        "gcl": 0.5,
        "notears": 1.0,      # [v2] NOTEARS非巡回性の最終目標係数
        "anchor_M": 0.3,     # [v2] Mのアンカーサポート正則化
        "anchor_B": 0.1,     # [v2] Bの対角持続性正則化
        "scale": 0.0,
        "innovation": 0.0,   # A2 の革新性の罰則(2026-09-29)。0 なら従来と完全に同一
    }


def _default_warmup_start():
    # 再構成を先に安定させてから因果構造系の損失を導入する
    return {
        "kl_div": 0,
        "M_sparsity": 0,
        "B_sparsity": 0,
        "z_sparsity": 0,
        "gcl": 5_000,        # 再構成がある程度進んでから開始
        "notears": 5_000,
        "anchor_M": 10_000,  # NOTEARSがある程度効いてから開始
        "anchor_B": 10_000,
        "scale": 0,
        "innovation": 0,
    }


def _default_warmup_end():
    return {
        "kl_div": 0,
        "M_sparsity": 0,
        "B_sparsity": 0,
        "z_sparsity": 0,
        "gcl": 20_000,
        "notears": 20_000,
        "anchor_M": 30_000,
        "anchor_B": 30_000,
        "scale": 0,
        "innovation": 0,
    }


@dataclass
class GCLSAEConfig:
    # --- 次元・データ生成 ---
    x_dim: int = 3
    h_dim: int = 3
    z_dim: int = 12
    length: int = 1
    w_inst: float = 0.2
    noise_type: str = "laplace"
    noise_scale: float = 1.0
    num_domains: int = 8
    nonlinear_scale: float = 0.25
    # domain_mu_range: v1コメントでは0.05に縮小したが、その後の診断A
    # (mu_range スイープ、test5.py 参照)で「5.0 でないと GCL が学習
    # しない」ことが確認されたため 5.0 とされた。ただし診断1(2026-07-19)で
    # 構造復元には有害と判明し、理論改訂で位置変調自体が理論の前提を満たさない
    # ことも確定。論文プロトコルでは scaleonly モード(mu=0)を使う。
    domain_mu_range: float = 5.0
    # ドメインパラメータ生成モード: "shared"(v4再現) / "perdim" / "scaleonly"
    # (論文プロトコル。理論改訂 2026-07-19 のスケール変調ラプラス k=1 と整合)
    domain_param_mode: str = "shared"
    # 真値行列: "paper"(原論文。A8違反あり、v4再現用) / "a8_fixed"(論文プロトコル。
    # B の 0.6 エッジを h2→h1 から h3→h1 に移動して A8 を満たす。data.py 参照)
    true_matrix_variant: str = "paper"
    domain_scale_low: float = 0.6
    domain_scale_high: float = 1.4
    h0_scale: float = 1.0
    # 観測(混合)写像の種類。"tanh"(既定・従来動作)は x = A h + s·tanh(A h) で、
    # 線形写像 + 座標ごとの単調な歪みにとどまる(s=4.0 でも線形当てはめの 1-R^2 が 6.4%)。
    # "mlp" は x = A2·LeakyReLU(A h) で座標をまたいだ相互作用が入る(非線形 ICA 系の標準)。
    # mlp_slope=1.0 なら LeakyReLU が恒等写像になり厳密な線形 = 同じ族の中の対照条件。
    mixing_mode: str = "tanh"
    mlp_slope: float = 0.2

    # --- 最適化 ---
    lr: float = 8e-3
    wd: float = 6e-4
    total_steps: int = 50_000
    batch_size: int = 1024
    seed: int = 44

    # --- モデル ---
    topk: int = 3
    hidden_dim: int = 64
    M_mask: str = "off_diag"   # [v2修正1] NOTEARS運用のため off_diag
    M_scale: float = 2.0
    # GCL スコアラーの形: "v4"(旧形、再現用) / "k1"(理論形 r = Σλ_i(u)|ε_i| + β(u) + α(ε)。
    # docs/papers/定式化.md §5.1。u単独項・ε単独項がないと最適logitを表現できない)
    gcl_score_form: str = "v4"
    # False にすると v3 以前の素の randperm 負例に戻す(負例修正の ablation 用)。
    # 「負例」に同ドメインが約 1/num_domains の割合で混入する。
    gcl_neg_resample: bool = True
    # 負例に同ドメインを混ぜる割合(誤ラベル率)。0.0 = 完全除外、1/num_domains が
    # 素の randperm(gcl_neg_resample=False)に相当する。負例修正がなぜ効くのかを
    # 「誤ラベル率に対して単調に悪化するか」で確かめるためのノブ。
    # 0.0 のときは乱数を消費しないので、既存ランの再現性は保たれる。
    gcl_mislabel_rate: float = 0.0
    # このステップ数まで GCL 損失の勾配をエンコーダ・B・M へ流さない(スコアラーは学習する)。
    # 係数 0 の warmup はスコアラーを恒久的に潰すため使えないので、逆伝播だけ切る方式にする。
    gcl_detach_until: int = 0
    # 診断用: B/M を真値で初期化する。学習を進めて真値から離れるなら
    # 「損失の最適解が真値でない」ことの直接証拠になる(2026-07-21、後期劣化の切り分け)。
    # 乱数消費順序は変えない(randn による初期化の後に上書きするだけ)。
    init_BM_from_true: bool = False

    # --- 損失係数・ウォームアップ ---
    target_coeffs: dict = field(default_factory=_default_target_coeffs)
    warmup_start: dict = field(default_factory=_default_warmup_start)
    warmup_end: dict = field(default_factory=_default_warmup_end)
    anchor_margin: float = 0.1
    diag_margin: float = 0.1

    # --- 評価・後処理 ---
    log_interval: int = 100
    lingam_eval_batches: int = 20
    mcc_threshold: float = 0.9
    independence_threshold: float = 0.15
    # SHD のエッジ判定閾値。真値の最小エントリ(w_inst=0.2)の半分を既定とする。
    shd_threshold: float = 0.1

    # --- 実験管理 ---
    fix_version: str = "v4_negsampling_fix"
    wandb_project: str = "overcomplete-temporal-causal-gcl-sae"

    @property
    def lingam_eval_samples(self) -> int:
        return self.lingam_eval_batches * self.batch_size

    @classmethod
    def from_yaml(cls, path: str) -> "GCLSAEConfig":
        with open(path) as f:
            raw = yaml.load(f, _StrictLoader) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> "GCLSAEConfig":
        valid = {f.name for f in fields(cls)}
        unknown = set(raw) - valid
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        cfg = cls()
        for key, value in raw.items():
            current = getattr(cfg, key)
            if isinstance(current, dict) and isinstance(value, dict):
                current.update(value)  # dict はキー単位でマージ(部分上書き可)
            else:
                setattr(cfg, key, value)
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)

    def save_yaml(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, allow_unicode=True, sort_keys=False)
