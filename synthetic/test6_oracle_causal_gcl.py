"""テスト6 (Phase A 診断1): オラクル h による GCL+因果行列学習の切り分け
============================================================
背景:
    GCL 単体(test5, 診断A: mu_range=5.0)は学習できるのに、
    本学習(エンコーダとの結合系)では 50k ステップで MCC 未収束。

目的:
    エンコーダを完全に除外し、真の h をそのまま与えて
    「GCL + 因果行列 (B, M) の学習だけで真の構造が復元できるか」を検証する。
    これで問題が (a) GCL/因果側の目的関数 か (b) エンコーダとの結合 かを
    切り分ける。

バリアント(同一 seed・同一データ生成で3条件):
    full   : default.yaml と同じ損失係数(kl_div=0.1, gcl=0.5, ...)
    no_kl  : kl_div=0。mu_range=5.0 では真の |eps| が大きいため、
             kl_div(残差L1)最小化が真の (B,M) と直接衝突する仮説の検証。
    no_gcl : gcl=0。復元できた場合に GCL の寄与かどうかの帰属。

判定:
    - full 成功                  → 因果+GCL側は健全。問題はエンコーダ結合(診断3へ)
    - full 失敗 & no_kl 成功     → kl_div × mu_range=5.0 の干渉が原因(診断6確定)
    - full/no_kl とも失敗        → 目的関数自体が (B,M) を同定できない。損失設計の見直し
    - no_gcl も同等に成功        → この設定では GCL が構造復元に寄与していない(要考察)

実行方法:
    ../.venv/bin/python test6_oracle_causal_gcl.py
    ../.venv/bin/python test6_oracle_causal_gcl.py --total-steps 3000  # 短縮
============================================================
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import special_ortho_group
from tqdm import tqdm

from gcl_sae.config import GCLSAEConfig
from gcl_sae.data import generate_orthonormal_U, generate_synthetic_data
from gcl_sae.losses import (
    anchor_support_loss,
    diagonal_persistence_loss,
    notears_acyclicity_penalty,
)
from gcl_sae.model import OvercompleteTemporalCausalGCLSAE
from utils import set_seed

VARIANT_COEFF_OVERRIDES = {
    "full": {},
    "no_kl": {"kl_div": 0.0},
    "no_gcl": {"gcl": 0.0},
    # 真の M にゼロ列があると anchor_support_loss(各列に margin 以上の
    # 排他的エントリを強制)が偽エントリを作る疑いの検証用
    "no_anchor": {"anchor_M": 0.0},
    # GCL の寄与の帰属確認用(anchor off のうえで GCL の有無を比較)
    "no_anchor_no_gcl": {"anchor_M": 0.0, "gcl": 0.0},
}

# データ生成モード(サフィックスで指定):
#   (なし)       : 従来デフォルト(mu/scale とも全成分共有 linspace)
#   _perdim      : mu, scale とも成分ごとに独立な一様乱数(SV条件を満たす)
#   _scaleonly   : mu=0 固定、scale のみ成分ごとに独立(原論文プロトコル最小差分。
#                  原論文のノイズは laplace(0, scale) で平均0のため、mu=0 の
#                  スケール変調が原論文設定と最も整合する)


def parse_variant(variant: str):
    if variant.endswith("_perdim"):
        base, mode = variant[: -len("_perdim")], "perdim"
    elif variant.endswith("_scaleonly"):
        base, mode = variant[: -len("_scaleonly")], "scaleonly"
    else:
        base, mode = variant, "shared"
    if base not in VARIANT_COEFF_OVERRIDES:
        raise ValueError(f"Unknown variant: {variant}")
    return base, mode


def eps_recovery_corr(eps_hat: np.ndarray, eps_true: np.ndarray) -> float:
    """成分ごとの corr(eps_hat_i, eps_true_i) の平均(オラクルなので置換不要)。"""
    corrs = [
        np.corrcoef(eps_hat[:, i], eps_true[:, i])[0, 1]
        for i in range(eps_true.shape[1])
    ]
    return float(np.mean(corrs))


def run_variant(variant: str, cfg: GCLSAEConfig, total_steps: int, log_interval: int,
                h0_scale: float = 1.0, length: int = 1):
    """length > 1 の場合、最後の2時刻 (h_{L-1}, h_L) を estimate_prior に与える。
    h_0 ~ U(0,1) は分散が小さく B の識別信号が弱いが、1ステップ以上遷移した
    h はノイズ駆動で分散が大きい(burn-in)。原論文の長系列設定に忠実な B 対策。"""
    base, mode = parse_variant(variant)

    # 全バリアントで同一の初期化・データ列にするため、バリアント開始ごとに再シード
    set_seed(cfg.seed)

    B = np.array([[0.4, 0.6, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    M = np.array([[0, 0, 0], [cfg.w_inst, 0, 0], [0, cfg.w_inst, 0]], dtype=np.float32)
    A = special_ortho_group.rvs(3).astype(np.float32)
    U = generate_orthonormal_U(cfg.z_dim, cfg.h_dim)

    if mode == "perdim":
        domain_mu = np.random.uniform(
            -cfg.domain_mu_range, cfg.domain_mu_range, (cfg.num_domains, cfg.h_dim)
        ).astype(np.float32)
        domain_scale = np.random.uniform(
            0.6, 1.4, (cfg.num_domains, cfg.h_dim)
        ).astype(np.float32)
    elif mode == "scaleonly":
        domain_mu = np.zeros((cfg.num_domains, cfg.h_dim), dtype=np.float32)
        domain_scale = np.random.uniform(
            0.6, 1.4, (cfg.num_domains, cfg.h_dim)
        ).astype(np.float32)
    else:
        domain_mu = None
        domain_scale = None

    coeffs = dict(cfg.target_coeffs)
    coeffs.update(VARIANT_COEFF_OVERRIDES[base])

    # 本番と同一のコードパス (estimate_prior / gcl_loss / get_M) を検証するため
    # フルモデルを構築し、因果行列と GCL スコアラーのみを最適化する
    model = OvercompleteTemporalCausalGCLSAE(
        x_dim=cfg.x_dim, h_dim=cfg.h_dim, z_dim=cfg.z_dim, U=U,
        num_domains=cfg.num_domains, hidden_dim=cfg.hidden_dim, topk=cfg.topk,
        M_mask=cfg.M_mask, M_scale=cfg.M_scale,
    )
    trainable = [model.B, model.M,
                 *model.u_embedding.parameters(), *model.gcl_param_net.parameters()]
    optimizer = torch.optim.Adam(trainable, lr=cfg.lr, weight_decay=cfg.wd)

    history = []
    with tqdm(total=total_steps, desc=f"[{variant}]") as pbar:
        for step in range(total_steps):
            batch = generate_synthetic_data(
                B=B, M=M, A=A, U=U, num_samples=cfg.batch_size,
                noise_type=cfg.noise_type, noise_scale=cfg.noise_scale, length=length,
                num_domains=cfg.num_domains, nonlinear_scale=cfg.nonlinear_scale,
                domain_mu_range=cfg.domain_mu_range,
                domain_mu=domain_mu, domain_scale=domain_scale, h0_scale=h0_scale,
            )
            # u/eps は最終時刻のものが返るため、最後の2時刻とペアが揃う
            h_true = torch.tensor(batch["H"][:, -2:, :], dtype=torch.float32)
            u = torch.tensor(batch["u"], dtype=torch.long)

            optimizer.zero_grad()
            eps_hat = model.estimate_prior(h_true)  # (I-M̂)h_1 - B̂h_0
            gcl_loss = model.gcl_loss(eps_hat, u)

            kl_div = torch.abs(eps_hat).mean()
            M_current = model.get_M()
            notears_loss = notears_acyclicity_penalty(M_current)
            anchor_M_loss = anchor_support_loss(M_current, margin=cfg.anchor_margin)
            anchor_B_loss = diagonal_persistence_loss(model.B, margin=cfg.diag_margin)
            M_sparsity_loss = torch.abs(M_current).sum()
            B_sparsity_loss = torch.abs(model.B).sum()

            # オラクル h では eps_hat が最初から意味を持つためウォームアップ無し
            loss = (
                coeffs["kl_div"] * kl_div
                + coeffs["gcl"] * gcl_loss
                + coeffs["notears"] * notears_loss
                + coeffs["anchor_M"] * anchor_M_loss
                + coeffs["anchor_B"] * anchor_B_loss
                + coeffs["M_sparsity"] * M_sparsity_loss
                + coeffs["B_sparsity"] * B_sparsity_loss
            )
            loss.backward()
            optimizer.step()

            if step % log_interval == 0 or step == total_steps - 1:
                with torch.no_grad():
                    B_est = model.B.numpy()
                    M_est = model.get_M().numpy()
                    B_err = float(np.abs(B_est - B).sum())          # オラクルなので置換・符号補正なし
                    M_err = float(np.abs(M_est - M).sum())
                    eps_corr = eps_recovery_corr(eps_hat.numpy(), batch["eps"])
                row = {
                    "step": step, "loss": float(loss.item()),
                    "gcl_loss": float(gcl_loss.item()), "kl_div": float(kl_div.item()),
                    "B_err": B_err, "M_err": M_err, "eps_corr": eps_corr,
                }
                history.append(row)
                pbar.set_postfix({"B_err": f"{B_err:.3f}", "M_err": f"{M_err:.3f}",
                                  "gcl": f"{gcl_loss.item():.3f}"})
            pbar.update(1)

    # --- 最終評価 ---
    with torch.no_grad():
        eval_batch = generate_synthetic_data(
            B=B, M=M, A=A, U=U, num_samples=5000,
            noise_type=cfg.noise_type, noise_scale=cfg.noise_scale, length=length,
            num_domains=cfg.num_domains, nonlinear_scale=cfg.nonlinear_scale,
            domain_mu_range=cfg.domain_mu_range,
            domain_mu=domain_mu, domain_scale=domain_scale, h0_scale=h0_scale,
        )
        h_eval = torch.tensor(eval_batch["H"][:, -2:, :], dtype=torch.float32)
        eps_hat_eval = model.estimate_prior(h_eval).numpy()
        corr_matrix = np.corrcoef(eps_hat_eval.T)
        h_dim = cfg.h_dim
        off_diag_corr = float(np.abs(corr_matrix - np.eye(h_dim)).sum() / (h_dim * (h_dim - 1)))

        B_est = model.B.numpy()
        M_est = model.get_M().numpy()

    chance = float(2 * np.log(2))
    final = history[-1]
    result = {
        "variant": variant,
        "coeffs": coeffs,
        "B_true": B.tolist(), "B_est": B_est.tolist(),
        "M_true": M.tolist(), "M_est": M_est.tolist(),
        "B_err": final["B_err"], "M_err": final["M_err"],
        "eps_corr": eps_recovery_corr(eps_hat_eval, eval_batch["eps"]),
        "eps_independence_off_diag_corr": off_diag_corr,
        "gcl_loss_final": final["gcl_loss"], "gcl_chance": chance,
        "gcl_learned": final["gcl_loss"] < chance * 0.7,
        "recovered": final["B_err"] + final["M_err"] < 0.3,
        "history": history,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="Phase A 診断1: オラクルhでのGCL+因果行列学習")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--total-steps", type=int, default=10_000)
    parser.add_argument("--log-interval", type=int, default=200)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--wd", type=float, default=None,
                        help="weight decay の上書き(wd が弱信号の B を潰す仮説の検証用)")
    parser.add_argument("--mu-range", type=float, default=None,
                        help="domain_mu_range の上書き(ノイズが B 信号を圧倒する仮説の検証用)")
    parser.add_argument("--h0-scale", type=float, default=1.0,
                        help="h_0 ~ U(0, h0_scale)。分散を上げて B の識別信号を強める検証用")
    parser.add_argument("--length", type=int, default=1,
                        help="系列長。>1 で burn-in 後の最終2時刻を学習に使う(原論文の長系列設定に忠実な B 対策)")
    parser.add_argument("--variants", type=str,
                        default="full,no_kl,no_gcl,full_perdim,no_kl_perdim")
    args = parser.parse_args()

    cfg = GCLSAEConfig.from_yaml(args.config)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.wd is not None:
        cfg.wd = args.wd
    if args.mu_range is not None:
        cfg.domain_mu_range = args.mu_range

    variants = args.variants.split(",")
    for v in variants:
        parse_variant(v)  # 不正な名前なら即エラー

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(repo_root, "results", "synthetic",
                           f"{datetime.now():%Y%m%d_%H%M%S}_oracle_diag1")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print("テスト6 (Phase A 診断1): オラクル h での GCL+因果行列学習")
    print(f"設定: num_domains={cfg.num_domains}, mu_range={cfg.domain_mu_range}, "
          f"steps={args.total_steps}, seed={cfg.seed}")
    print("=" * 70)

    results = []
    for variant in variants:
        print(f"\n--- variant: {variant} ---")
        r = run_variant(variant, cfg, args.total_steps, args.log_interval,
                        h0_scale=args.h0_scale, length=args.length)
        results.append(r)
        print(f"  B_err={r['B_err']:.4f}  M_err={r['M_err']:.4f}  "
              f"eps_corr={r['eps_corr']:.4f}  独立性={r['eps_independence_off_diag_corr']:.4f}")
        print(f"  gcl_loss={r['gcl_loss_final']:.4f} (chance={r['gcl_chance']:.4f}, "
              f"学習{'成功' if r['gcl_learned'] else '未達'})  "
              f"構造復元: {'✓' if r['recovered'] else '✗'}")
        print(f"  B_est:\n{np.array(r['B_est']).round(3)}")
        print(f"  M_est:\n{np.array(r['M_est']).round(3)}")

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"config": cfg.to_dict(), "total_steps": args.total_steps,
                   "results": results}, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------
    # まとめと判定
    # ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("結果まとめ")
    print("=" * 70)
    print(f"{'variant':>8s} | {'B_err':>8s} | {'M_err':>8s} | {'eps_corr':>8s} | "
          f"{'gcl学習':>6s} | {'復元':>4s}")
    print("-" * 70)
    by_name = {}
    for r in results:
        by_name[r["variant"]] = r
        print(f"{r['variant']:>8s} | {r['B_err']:>8.4f} | {r['M_err']:>8.4f} | "
              f"{r['eps_corr']:>8.4f} | {'✓' if r['gcl_learned'] else '✗':>5s} | "
              f"{'✓' if r['recovered'] else '✗':>4s}")

    print("\n" + "=" * 70)
    print("判定")
    print("=" * 70)
    full = by_name.get("full")
    no_kl = by_name.get("no_kl")
    no_gcl = by_name.get("no_gcl")
    if full and full["recovered"]:
        print("✓ full が構造復元に成功 → GCL+因果側の目的関数は健全。")
        print("  → 未収束の原因はエンコーダとの結合にある。診断3(ウォームアップablation)へ。")
        if no_gcl and no_gcl["recovered"]:
            print("  注意: no_gcl でも復元できている → この設定では GCL が構造復元に")
            print("  寄与していない可能性。GCL の役割(ドメイン情報の利用)を要考察。")
    elif no_kl and no_kl["recovered"]:
        print("✗ full は失敗したが no_kl は成功 → kl_div × mu_range=5.0 の干渉が原因。")
        print("  → 診断6確定。kl_div 係数の廃止/縮小、または scale 損失への置換を検討。")
    else:
        print("✗ full も no_kl も失敗 → オラクル h でも (B,M) を同定できていない。")
        print("  → 目的関数・最適化自体の問題。lr/初期化/制約(NOTEARS係数)を疑う。")

    perdim_results = [r for r in results if r["variant"].endswith("_perdim")]
    shared_failed = full is not None and not full["recovered"]
    if perdim_results:
        any_perdim_ok = any(r["recovered"] for r in perdim_results)
        if any_perdim_ok and shared_failed:
            ok = [r["variant"] for r in perdim_results if r["recovered"]]
            print(f"\n✓ 成分ごとドメインパラメータ ({', '.join(ok)}) では構造復元に成功。")
            print("  → 全成分共有の mu/scale によるドメイン変動のランク不足(A3違反)が")
            print("    根本原因と確定。データ生成をper-dim化して本学習を再検証する。")
        elif not any_perdim_ok:
            print("\n✗ per-dim 化しても復元せず → A3ランク仮説だけでは説明できない。")

    print(f"\n[saved] {out_dir}")


if __name__ == "__main__":
    main()
