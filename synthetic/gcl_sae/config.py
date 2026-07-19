"""ハイパーパラメータ設定: dataclass + YAML 読込。

省略されたキーはデフォルト値(= v4 の値)を継承する。
dict 型のフィールド(target_coeffs 等)はキー単位でマージする。
"""

from dataclasses import dataclass, field, asdict, fields

import yaml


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
    # しない」ことが確認されたため 5.0 が現在の確定値。
    domain_mu_range: float = 5.0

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

    # --- 実験管理 ---
    fix_version: str = "v4_negsampling_fix"
    wandb_project: str = "overcomplete-temporal-causal-gcl-sae"

    @property
    def lingam_eval_samples(self) -> int:
        return self.lingam_eval_batches * self.batch_size

    @classmethod
    def from_yaml(cls, path: str) -> "GCLSAEConfig":
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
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
