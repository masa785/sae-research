"""GCL-SAE 学習エントリポイント.

使い方:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml --seed 45 --total-steps 150000 --tag long_seed45
    python train.py --config configs/default.yaml --wandb-mode disabled --total-steps 500  # 動作確認用

実行ごとに results/synthetic/<YYYYMMDD_HHMM>_<tag>/ に
config.yaml / metrics.json / history.jsonl / 行列図 / model.pt を保存する
(wandb への逐次ログも従来通り併用)。
"""

import argparse
import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from scipy.stats import special_ortho_group
from tqdm import tqdm

from gcl_sae.config import GCLSAEConfig
from gcl_sae.data import (
    check_sv_condition,
    generate_orthonormal_U,
    generate_synthetic_data,
    make_domain_params,
    make_true_matrices,
)
from gcl_sae.identifiability import check_a8_structural_minimality
from gcl_sae.losses import (
    LossWeightScheduler,
    anchor_support_loss,
    diagonal_persistence_loss,
    notears_acyclicity_penalty,
    innovation_penalty,
)
from gcl_sae.model import OvercompleteTemporalCausalGCLSAE
from gcl_sae.postprocess import run_lingam_postprocess
from utils import compute_mcc, create_matrix_figure, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train Overcomplete Temporal Causal GCL-SAE")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    # よく振るハイパラのみ個別上書きを用意(それ以外は YAML を編集する)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--num-domains", type=int, default=None)
    parser.add_argument("--domain-mu-range", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--tag", type=str, default=None, help="結果ディレクトリ名の接尾辞")
    parser.add_argument("--wandb-mode", type=str, default="online",
                        choices=["online", "offline", "disabled"])
    parser.add_argument("--results-root", type=str, default=None,
                        help="デフォルト: <repo>/results/synthetic")
    parser.add_argument("--no-postprocess", action="store_true", help="LiNGAM後処理をスキップ")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = GCLSAEConfig.from_yaml(args.config)
    for name in ["seed", "total_steps", "num_domains", "lr"]:
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, value)
    if args.domain_mu_range is not None:
        cfg.domain_mu_range = args.domain_mu_range

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 結果保存ディレクトリ ---
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_root = args.results_root or os.path.join(repo_root, "results", "synthetic")
    tag = args.tag or f"seed{cfg.seed}"
    out_dir = os.path.join(results_root, f"{datetime.now():%Y%m%d_%H%M%S}_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    cfg.save_yaml(os.path.join(out_dir, "config.yaml"))
    print(f"[results] {out_dir}")

    # --- 乱数と真の構造の生成 ---
    # 注意: set_seed 以降の乱数消費順序 (A -> U -> モデル初期化 -> 学習ループ)
    # は旧 synthetic_gcl_v4_negsampling_fixed.py と同一に保つこと(再現性・等価性のため)。
    set_seed(cfg.seed)

    B, M = make_true_matrices(cfg.true_matrix_variant, w_inst=cfg.w_inst, h_dim=cfg.h_dim)
    # x_dim=3 のとき rvs(3) となり従来と同一(乱数消費順序・行列とも不変)。
    # x_dim > h_dim も許すため観測次元で直交群を引き、先頭 h_dim 列を使う。
    A = special_ortho_group.rvs(cfg.x_dim).astype(np.float32)[:, :cfg.h_dim]
    # mlp 混合の第2層。**tanh モードでは乱数を消費しない**ので既存ランの再現性は不変。
    A2 = (special_ortho_group.rvs(cfg.x_dim).astype(np.float32)
          if cfg.mixing_mode == "mlp" else None)
    U = generate_orthonormal_U(cfg.z_dim, cfg.h_dim)

    # ドメインパラメータ(shared モードでは None/None → v4 と同一の乱数消費順序を保つ)
    domain_mu, domain_scale = make_domain_params(
        cfg.domain_param_mode, cfg.num_domains, cfg.h_dim,
        mu_range=cfg.domain_mu_range,
        scale_low=cfg.domain_scale_low, scale_high=cfg.domain_scale_high,
    )

    # --- 同定可能性の前提チェック(真値のみに依存。乱数は消費しない) ---
    # A8(構造最小性): 部分縮約競合の全列挙による反証可能性チェック
    a8_result = check_a8_structural_minimality(M, [B])
    # SV条件(k=1): 自然パラメータ差分行列のランク検証
    if domain_scale is not None:
        sv_result = check_sv_condition(domain_scale)
        status = "✓" if sv_result["ok"] else "✗"
        print(f"[SV check] {status} rank={sv_result['rank']}/{sv_result['required_rank']}, "
              f"num_domains={sv_result['num_domains']} (必要 {sv_result['required_domains']})")
    else:
        sv_result = None
        print("[SV check] skip (shared モードは全成分共有のためSV条件を満たさない。v4再現用)")

    loss_scheduler = LossWeightScheduler(cfg.target_coeffs, cfg.warmup_start, cfg.warmup_end)

    wandb_run = wandb.init(
        project=cfg.wandb_project,
        mode=args.wandb_mode,
        config={
            **cfg.to_dict(),
            "B": json.dumps(B.tolist()), "M": json.dumps(M.tolist()),
            "A": json.dumps(A.tolist()), "U": json.dumps(U.tolist()),
            "out_dir": out_dir,
        },
    )

    model = OvercompleteTemporalCausalGCLSAE(
        x_dim=cfg.x_dim, h_dim=cfg.h_dim, z_dim=cfg.z_dim, U=U, num_domains=cfg.num_domains,
        hidden_dim=cfg.hidden_dim, topk=cfg.topk, M_mask=cfg.M_mask, M_scale=cfg.M_scale,
        gcl_score_form=cfg.gcl_score_form, gcl_neg_resample=cfg.gcl_neg_resample,
        gcl_mislabel_rate=cfg.gcl_mislabel_rate,
    ).to(device)

    if cfg.init_BM_from_true:
        # 診断用: B/M を真値に置く。get_M() は tanh(M)*M_scale なので M 側は逆変換する。
        # 真値が最適解なら学習を進めても留まるはず。離れるなら損失の最適解が真値でない。
        with torch.no_grad():
            model.B.copy_(torch.tensor(B, dtype=torch.float32, device=device))
            m_ratio = np.clip(M / cfg.M_scale, -0.999, 0.999)
            model.M.copy_(torch.tensor(np.arctanh(m_ratio), dtype=torch.float32, device=device))
        print("[init] B/M を真値で初期化した(診断モード)")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)

    history = []
    history_path = os.path.join(out_dir, "history.jsonl")

    with tqdm(total=cfg.total_steps) as pbar:
        for step in range(cfg.total_steps):
            try:
                batch = generate_synthetic_data(
                    B=B, M=M, A=A, U=U, num_samples=cfg.batch_size,
                    noise_type=cfg.noise_type, noise_scale=cfg.noise_scale, length=cfg.length,
                    num_domains=cfg.num_domains, nonlinear_scale=cfg.nonlinear_scale,
                    domain_mu_range=cfg.domain_mu_range,
                    domain_mu=domain_mu, domain_scale=domain_scale, h0_scale=cfg.h0_scale,
                    mixing_mode=cfg.mixing_mode, A2=A2, mlp_slope=cfg.mlp_slope,
                )
                # length>1(burn-in)では最終2時刻のみを学習に使う
                # (u/eps は最終時刻のものが返るため、最後の2時刻とペアが揃う。
                #  estimate_prior は h[:,0], h[:,1] を使う設計なのでスライスで対応)
                X_batch, H_batch = batch["X"][:, -2:, :], batch["H"][:, -2:, :]
                U_batch = batch["u"]

                optimizer.zero_grad()

                X_batch = torch.tensor(X_batch, dtype=torch.float32).to(device)
                U_batch = torch.tensor(U_batch, dtype=torch.long).to(device)

                outputs = model(X_batch, U_batch,
                                gcl_detach=step < cfg.gcl_detach_until)
                Z_hat_batch = outputs["z_hat"]
                H_hat_batch = outputs["h_hat"]
                X_hat_batch = outputs["x_hat"]
                eps_hat_batch = outputs["eps_hat"]

                # --- 各損失の計算 ---
                recon_loss = F.mse_loss(X_hat_batch, X_batch)
                kl_div = torch.abs(eps_hat_batch).mean()
                M_current = model.get_M()
                B_sparsity_loss = torch.abs(model.B).sum()
                M_sparsity_loss = torch.abs(M_current).sum()
                z_sparsity_loss = torch.abs(Z_hat_batch).mean()
                gcl_loss = outputs["gcl_loss"]

                notears_loss = notears_acyclicity_penalty(M_current)
                anchor_M_loss = anchor_support_loss(M_current, margin=cfg.anchor_margin)
                anchor_B_loss = diagonal_persistence_loss(model.B, margin=cfg.diag_margin)

                # スケール正規化ロス (仮定A5Block: 正規化制約)
                eps_var = torch.var(eps_hat_batch, dim=0)  # 各次元の分散 (h_dim,)
                scale_loss = torch.mean((eps_var - 1.0) ** 2)
                # A2 の革新性: eps_t は h_{t-1} と無相関(係数 0 なら従来と同一の計算経路)
                innovation_loss = innovation_penalty(eps_hat_batch, H_hat_batch[:, 0, :])

                # ウォームアップされた係数を取得
                c_kl = loss_scheduler.get("kl_div", step)
                c_Msp = loss_scheduler.get("M_sparsity", step)
                c_Bsp = loss_scheduler.get("B_sparsity", step)
                c_zsp = loss_scheduler.get("z_sparsity", step)
                c_gcl = loss_scheduler.get("gcl", step)
                c_notears = loss_scheduler.get("notears", step)
                c_anchor_M = loss_scheduler.get("anchor_M", step)
                c_anchor_B = loss_scheduler.get("anchor_B", step)
                c_scale = loss_scheduler.get("scale", step)
                c_innov = loss_scheduler.get("innovation", step)

                loss = (
                    recon_loss
                    + c_kl * kl_div
                    + c_Msp * M_sparsity_loss
                    + c_Bsp * B_sparsity_loss
                    + c_zsp * z_sparsity_loss
                    + c_gcl * gcl_loss
                    + c_notears * notears_loss
                    + c_anchor_M * anchor_M_loss
                    + c_anchor_B * anchor_B_loss
                    + c_scale * scale_loss
                    + c_innov * innovation_loss
                )

                loss.backward()
                optimizer.step()

                if step % cfg.log_interval == 0:
                    h_flat = H_batch.reshape(-1, cfg.h_dim).T
                    h_hat_flat = H_hat_batch.detach().cpu().numpy().reshape(-1, cfg.h_dim).T
                    mcc_dict = compute_mcc(h_flat, h_hat_flat, dict_size=cfg.h_dim, return_dict=True)
                    mcc = mcc_dict["mcc"]
                    cc = mcc_dict["cc"]

                    wandb_run.log({
                        "loss": loss.item(), "recon_loss": recon_loss.item(),
                        "kl_div": kl_div.item(), "gcl_loss": gcl_loss.item(),
                        "notears_loss": notears_loss.item(),
                        "anchor_M_loss": anchor_M_loss.item(),
                        "anchor_B_loss": anchor_B_loss.item(),
                        "scale_loss": scale_loss.item(),
                        "innovation_loss": innovation_loss.item(),
                        "z_sparsity_loss": z_sparsity_loss.item(),
                        "B_sparsity_loss": B_sparsity_loss.item(),
                        "M_sparsity_loss": M_sparsity_loss.item(),
                        "mcc": mcc,
                        "coeff/gcl": c_gcl, "coeff/notears": c_notears,
                        "coeff/anchor_M": c_anchor_M, "coeff/anchor_B": c_anchor_B,
                        "coeff/scale": c_scale,
                    }, step=step)

                    B_est = model.B.detach().cpu().numpy()
                    B_est_permutated = B_est[:, mcc_dict["col_ind"]][mcc_dict["col_ind"], :]
                    M_est = model.get_M().detach().cpu().numpy()
                    M_est_permutated = M_est[:, mcc_dict["col_ind"]][mcc_dict["col_ind"], :]

                    B_err = np.abs(np.abs(B_est_permutated) - B).sum()
                    M_err = np.abs(np.abs(M_est_permutated) - M).sum()
                    wandb_run.log({"B_err": B_err, "M_err": M_err, "err": B_err + M_err}, step=step)

                    row = {
                        "step": step, "loss": loss.item(), "recon_loss": recon_loss.item(),
                        "gcl_loss": gcl_loss.item(), "mcc": float(mcc),
                        "B_err": float(B_err), "M_err": float(M_err),
                    }
                    history.append(row)
                    with open(history_path, "a") as f:
                        f.write(json.dumps(row) + "\n")

                    if step % (cfg.log_interval * 10) == 0:
                        B_fig = create_matrix_figure(B_est, title="B matrix", vmin=0, vmax=1)
                        B_fig_p = create_matrix_figure(B_est_permutated, title="B matrix (permutated)", vmin=0, vmax=1)
                        M_fig = create_matrix_figure(M_est, title="M matrix", vmin=0, vmax=1)
                        M_fig_p = create_matrix_figure(M_est_permutated, title="M matrix (permutated)", vmin=0, vmax=1)
                        CC_fig = create_matrix_figure(cc, title="CC matrix", vmin=0, vmax=1)

                        wandb_run.log({
                            "valid/B_matrix": wandb.Image(B_fig),
                            "valid/B_matrix_permutated": wandb.Image(B_fig_p),
                            "valid/CC_matrix": wandb.Image(CC_fig),
                            "valid/M_matrix": wandb.Image(M_fig),
                            "valid/M_matrix_permutated": wandb.Image(M_fig_p),
                        }, step=step)

                        plt.close(B_fig); plt.close(CC_fig); plt.close(M_fig)
                        plt.close(B_fig_p); plt.close(M_fig_p)

                    pbar.set_postfix({"MCC": mcc, "Loss": loss.item()})

                pbar.update(1)

            except Exception as e:
                print(f"An error occurred: {e}")
                wandb_run.finish()
                raise

    # --- 学習終了時のローカル保存 ---
    B_est = model.B.detach().cpu().numpy()
    M_est = model.get_M().detach().cpu().numpy()
    for name, mat in [("B_matrix_final", B_est), ("M_matrix_final", M_est)]:
        fig = create_matrix_figure(mat, title=name, vmin=0, vmax=1)
        fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150)
        plt.close(fig)

    torch.save(
        {"model_state_dict": model.state_dict(), "config": cfg.to_dict(),
         "B_true": B, "M_true": M, "A_true": A, "U_true": U, "A2_true": A2},
        os.path.join(out_dir, "model.pt"),
    )

    # --- LiNGAM後処理 ---
    postprocess_metrics = None
    if not args.no_postprocess:
        postprocess_metrics = run_lingam_postprocess(
            model, cfg, B, M, A, U, device, wandb_run,
            wandb_mode=args.wandb_mode, out_dir=out_dir,
            domain_mu=domain_mu, domain_scale=domain_scale, A2=A2,
        )

    metrics = {
        "wandb_run_id": wandb_run.id,
        "final_step_metrics": history[-1] if history else None,
        "postprocess": postprocess_metrics,
        "a8_check": {"a8_ok": a8_result["a8_ok"], "true_count": a8_result["true_count"],
                     "num_checked": a8_result["num_checked"],
                     "violations": a8_result["violations"]},
        "sv_check": sv_result,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\n[saved] {out_dir}")

    wandb_run.finish()


if __name__ == "__main__":
    main()
