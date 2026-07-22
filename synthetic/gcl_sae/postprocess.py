"""学習後のLiNGAM後処理.

★★★ 重要な設計上の注意 ★★★
【誤り】eps_hat(残差ノイズ)にLiNGAMをかけてはいけない。
  理論のA1条件が明示する通り、eps_tは定義上「成分間が互いに独立」
  なノイズであり、M行列による因果構造はeps_tには一切含まれない。
  オラクルテスト(test1_oracle_lingam.py)で、真のepsにLiNGAMを
  かけると隣接行列が全てゼロになる(=因果構造が見つからない)
  ことが確認された。

【正しい設計】h_hat(潜在変数そのもの)にLiNGAMをかける。
  (I - M) h_t = B h_{t-1} + eps_t
  ⇔ h_t = M h_t + (B h_{t-1} + eps_t)
  これはLiNGAMの標準形 X = BX + e と一致する(X=h_t)。
  同一オラクルテストで、真のh_tにLiNGAMをかけると因果順序
  [0,1,2]が正確に復元されることを確認済み。
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

from gcl_sae.data import generate_synthetic_data
from utils import compute_mcc, create_matrix_figure


def run_lingam_postprocess(model, cfg, B, M, A, U, device, wandb_run, wandb_mode="online", out_dir=None,
                           domain_mu=None, domain_scale=None):
    """LiNGAMによる因果順序推定と、MCC/LiNGAMベース置換補正の比較評価。

    domain_mu / domain_scale: 学習時と同じドメインパラメータを渡すこと
    (per-dim / scaleonly モードでの分布ミスマッチ防止)。
    length>1(burn-in)では学習と同様に最終2時刻のみをモデルに入力する。

    Returns:
        metrics dict(LiNGAM が import できない場合は None)
    """
    print("\n" + "=" * 60)
    print("Post-processing: LiNGAM causal order estimation")
    print("=" * 60)

    try:
        from lingam import DirectLiNGAM
    except ImportError:
        print("[ERROR] `pip install lingam` を実行してください。")
        return None

    h_dim = cfg.h_dim
    model.eval()
    h_hat_collected = []       # LiNGAM は h_hat に適用する(eps_hat ではない)
    eps_collected_diag = []    # 独立性診断用にeps_hatも別途保持
    with torch.no_grad():
        for _ in range(cfg.lingam_eval_batches):
            eval_batch = generate_synthetic_data(
                B=B, M=M, A=A, U=U, num_samples=cfg.batch_size,
                noise_type=cfg.noise_type, noise_scale=cfg.noise_scale, length=cfg.length,
                num_domains=cfg.num_domains, nonlinear_scale=cfg.nonlinear_scale,
                domain_mu_range=cfg.domain_mu_range,
                domain_mu=domain_mu, domain_scale=domain_scale, h0_scale=cfg.h0_scale,
            )
            X_eval = torch.tensor(eval_batch["X"][:, -2:, :], dtype=torch.float32).to(device)
            U_eval = torch.tensor(eval_batch["u"], dtype=torch.long).to(device)
            eval_outputs = model(X_eval, U_eval)
            # h_hat の t=1 時点(構造方程式が適用された後のh)を使う。
            # h_hatは (batch, period, h_dim) なので t=1(length=1なら最後の時刻)。
            h_hat_collected.append(eval_outputs["h_hat"][:, 1, :].cpu().numpy())
            eps_collected_diag.append(eval_outputs["eps_hat"].cpu().numpy())

    h_hat_all = np.concatenate(h_hat_collected, axis=0)
    eps_all_diag = np.concatenate(eps_collected_diag, axis=0)
    print(f"Collected h_hat for LiNGAM: shape={h_hat_all.shape}")

    # 独立性診断は引き続きeps_hatに対して行う(こちらは正しい用途)
    corr_matrix = np.corrcoef(eps_all_diag.T)
    off_diag_corr = np.abs(corr_matrix - np.eye(h_dim)).sum() / (h_dim * (h_dim - 1))
    print(f"\n[診断] 推定ノイズ(eps_hat)間の平均絶対相関(独立性チェック用): {off_diag_corr:.4f}")
    lingam_reliable = off_diag_corr < cfg.independence_threshold
    if not lingam_reliable:
        print(f"[WARNING] ノイズ独立性が閾値{cfg.independence_threshold}を超過。エンコーダの学習が不十分な可能性。")

    lingam_model = DirectLiNGAM()
    lingam_model.fit(h_hat_all)
    causal_order = lingam_model.causal_order_
    print(f"Estimated causal order (LiNGAM on h_hat): {causal_order}")
    print(f"LiNGAM推定隣接行列(M_hatの直接推定値、参考):\n{lingam_model.adjacency_matrix_}")

    B_est_raw = model.B.detach().cpu().numpy()
    M_est_raw = model.get_M().detach().cpu().numpy()
    B_lingam_corrected = B_est_raw[causal_order][:, causal_order]
    M_lingam_corrected = M_est_raw[causal_order][:, causal_order]

    print(f"\nTrue B:\n{B}")
    print(f"LiNGAM-corrected B (abs):\n{np.abs(B_lingam_corrected)}")
    B_err_lingam = np.abs(np.abs(B_lingam_corrected) - B).sum()
    print(f"B error (LiNGAM corrected): {B_err_lingam:.4f}")

    print(f"\nTrue M:\n{M}")
    print(f"LiNGAM-corrected M (abs):\n{np.abs(M_lingam_corrected)}")
    M_err_lingam = np.abs(np.abs(M_lingam_corrected) - M).sum()
    print(f"M error (LiNGAM corrected): {M_err_lingam:.4f}")

    eval_batch_final = generate_synthetic_data(
        B=B, M=M, A=A, U=U, num_samples=5000,
        noise_type=cfg.noise_type, noise_scale=cfg.noise_scale, length=cfg.length,
        num_domains=cfg.num_domains, nonlinear_scale=cfg.nonlinear_scale,
        domain_mu_range=cfg.domain_mu_range,
        domain_mu=domain_mu, domain_scale=domain_scale, h0_scale=cfg.h0_scale,
    )
    X_final = torch.tensor(eval_batch_final["X"][:, -2:, :], dtype=torch.float32).to(device)
    U_final = torch.tensor(eval_batch_final["u"], dtype=torch.long).to(device)
    with torch.no_grad():
        final_outputs = model(X_final, U_final)
    H_final = eval_batch_final["H"][:, -2:, :]
    H_hat_final = final_outputs["h_hat"].cpu().numpy()

    h_flat_final = H_final.reshape(-1, h_dim).T
    h_hat_flat_final = H_hat_final.reshape(-1, h_dim).T
    mcc_dict_final = compute_mcc(h_flat_final, h_hat_flat_final, dict_size=h_dim, return_dict=True)
    print(f"\nFinal MCC: {mcc_dict_final['mcc']:.4f}")

    B_mcc_corrected = B_est_raw[:, mcc_dict_final["col_ind"]][mcc_dict_final["col_ind"], :]
    M_mcc_corrected = M_est_raw[:, mcc_dict_final["col_ind"]][mcc_dict_final["col_ind"], :]
    B_err_mcc = np.abs(np.abs(B_mcc_corrected) - B).sum()
    M_err_mcc = np.abs(np.abs(M_mcc_corrected) - M).sum()

    print("\n" + "-" * 60)
    print("比較: MCCベース置換補正 vs LiNGAMベース置換補正")
    print("-" * 60)
    print(f"{'':20s} {'B_err':>10s} {'M_err':>10s} {'合計':>10s}")
    print(f"{'MCCベース':20s} {B_err_mcc:>10.4f} {M_err_mcc:>10.4f} {B_err_mcc+M_err_mcc:>10.4f}")
    print(f"{'LiNGAMベース':20s} {B_err_lingam:>10.4f} {M_err_lingam:>10.4f} {B_err_lingam+M_err_lingam:>10.4f}")

    mcc_reliable = mcc_dict_final["mcc"] >= cfg.mcc_threshold
    print("\n" + "-" * 60)
    print("推奨判定")
    print("-" * 60)
    print(f"MCC = {mcc_dict_final['mcc']:.4f} (閾値{cfg.mcc_threshold}: {'達成' if mcc_reliable else '未達成'})")
    print(f"独立性 off_diag_corr = {off_diag_corr:.4f} (閾値{cfg.independence_threshold}: {'良好' if lingam_reliable else '不十分'})")

    if mcc_reliable and lingam_reliable:
        recommended = "LiNGAMベース"
    else:
        recommended = "MCCベース"
        print("[提案] 指標未達成のため、MCCベースの補正を採用することを推奨します。")

    print(f"\n>>> 推奨する補正方法: {recommended}")

    B_lingam_fig = create_matrix_figure(np.abs(B_lingam_corrected), title="B matrix (LiNGAM corrected)", vmin=0, vmax=1)
    M_lingam_fig = create_matrix_figure(np.abs(M_lingam_corrected), title="M matrix (LiNGAM corrected)", vmin=0, vmax=1)

    # MCC ヒートマップ: |corr(h_true, h_hat)| を Hungarian 対応付け順に列を並べ替え、
    # 対角が一致ペアの相関(= MCC の各成分)になるようにする。
    cc_matched = mcc_dict_final["cc"][:, mcc_dict_final["col_ind"]]
    mcc_fig = create_matrix_figure(
        cc_matched, title=f"MCC heatmap (MCC={mcc_dict_final['mcc']:.4f})", vmin=0, vmax=1)

    if out_dir is not None:
        B_lingam_fig.savefig(os.path.join(out_dir, "B_matrix_lingam_corrected.png"), dpi=150)
        M_lingam_fig.savefig(os.path.join(out_dir, "M_matrix_lingam_corrected.png"), dpi=150)
        mcc_fig.savefig(os.path.join(out_dir, "MCC_heatmap.png"), dpi=150)

    wandb_run_post = wandb.init(
        project=cfg.wandb_project,
        name=f"lingam_postprocess_{wandb_run.id}",
        config={"parent_run": wandb_run.id, "causal_order": [int(x) for x in causal_order]},
        mode=wandb_mode,
    )
    wandb_run_post.log({
        "postprocess/B_matrix_lingam_corrected": wandb.Image(B_lingam_fig),
        "postprocess/M_matrix_lingam_corrected": wandb.Image(M_lingam_fig),
        "postprocess/MCC_heatmap": wandb.Image(mcc_fig),
        "postprocess/noise_independence_off_diag_corr": off_diag_corr,
        "postprocess/lingam_reliable": lingam_reliable,
        "postprocess/mcc_reliable": mcc_reliable,
        "postprocess/recommended_method": recommended,
        "postprocess/B_err_lingam": B_err_lingam,
        "postprocess/M_err_lingam": M_err_lingam,
        "postprocess/B_err_mcc": B_err_mcc,
        "postprocess/M_err_mcc": M_err_mcc,
        "postprocess/final_mcc": mcc_dict_final["mcc"],
    })
    wandb_run_post.finish()
    plt.close(B_lingam_fig); plt.close(M_lingam_fig); plt.close(mcc_fig)
    print("\nLiNGAM後処理が完了しました。")

    return {
        "causal_order": [int(x) for x in causal_order],
        "noise_independence_off_diag_corr": float(off_diag_corr),
        "lingam_reliable": bool(lingam_reliable),
        "mcc_reliable": bool(mcc_reliable),
        "recommended_method": recommended,
        "B_err_lingam": float(B_err_lingam),
        "M_err_lingam": float(M_err_lingam),
        "B_err_mcc": float(B_err_mcc),
        "M_err_mcc": float(M_err_mcc),
        "final_mcc": float(mcc_dict_final["mcc"]),
    }
