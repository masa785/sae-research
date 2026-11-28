"""学習後のLiNGAM後処理.

★★★ 重要な設計上の注意 ★★★
【誤り】eps_hat(残差ノイズ)にLiNGAMをかけてはいけない。
  理論のA1条件が明示する通り、eps_tは定義上「成分間が互いに独立」
  なノイズであり、M行列による因果構造はeps_tには一切含まれない。
  オラクルテスト(test1_oracle_lingam.py)で、真のepsにLiNGAMを
  かけると隣接行列が全てゼロになる(=因果構造が見つからない)
  ことが確認された。

【誤り(2026-07-26 に判明)】h_hat そのものにLiNGAMをかけるのも誤り。
  h_t = M h_t + (B h_{t-1} + eps_t) をLiNGAMの標準形 X = BX + e とみなすと、
  「ノイズ」e = B h_{t-1} + eps_t になるが、**h_{t-1} の成分間は従属**
  (現行プロトコルでは相関 0.52〜0.73)なので e は独立にならず、LiNGAM の
  中核仮定を破る。オラクル(真の h)で causal_order が [1,2,0] と誤り、
  M に 0.59/0.80 の偽エッジが立つことを確認した。
  test1_oracle_lingam.py が [0,1,2] を復元できていたのは length=1 で h_0 が
  独立に近かったためで、burn-in(length=5)導入後は前提が成立しない。

【正しい設計】ラグ効果を除いた残差 r_t = h_t - B_hat h_{t-1} にLiNGAMをかける。
  (I - M) h_t = B h_{t-1} + eps_t ⇔ r_t = M h_t + eps_t であり、
  この eps_t は A1 により成分独立。同じオラクルで causal_order [0,1,2]、
  M_hat ≈ 0.21/0.31(真値 0.2/0.2)を復元することを確認済み。
  eps_hat((I-M)h_t - B h_{t-1})との違いに注意: そちらは M の効果まで
  除いてしまうため因果構造が残らない(上記の通り)。
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

from gcl_sae.data import generate_synthetic_data
from gcl_sae.metrics import align_signs, compute_shd, fix_gauge, shd_threshold_sweep
from utils import compute_mcc, create_matrix_figure


def run_lingam_postprocess(model, cfg, B, M, A, U, device, wandb_run, wandb_mode="online", out_dir=None,
                           domain_mu=None, domain_scale=None, A2=None):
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
    h_prev_collected = []      # h_hat の t=0(ラグ効果の除去に使う)
    h_hat_collected = []       # h_hat の t=1
    eps_collected_diag = []    # 独立性診断用にeps_hatも別途保持
    with torch.no_grad():
        for _ in range(cfg.lingam_eval_batches):
            eval_batch = generate_synthetic_data(
                B=B, M=M, A=A, U=U, num_samples=cfg.batch_size,
                noise_type=cfg.noise_type, noise_scale=cfg.noise_scale, length=cfg.length,
                num_domains=cfg.num_domains, nonlinear_scale=cfg.nonlinear_scale,
                domain_mu_range=cfg.domain_mu_range,
                domain_mu=domain_mu, domain_scale=domain_scale, h0_scale=cfg.h0_scale,
                mixing_mode=cfg.mixing_mode, A2=A2, mlp_slope=cfg.mlp_slope,
            )
            X_eval = torch.tensor(eval_batch["X"][:, -2:, :], dtype=torch.float32).to(device)
            U_eval = torch.tensor(eval_batch["u"], dtype=torch.long).to(device)
            eval_outputs = model(X_eval, U_eval)
            # h_hat は (batch, period, h_dim)。t=1 が構造方程式適用後の h_t。
            h_prev_collected.append(eval_outputs["h_hat"][:, 0, :].cpu().numpy())
            h_hat_collected.append(eval_outputs["h_hat"][:, 1, :].cpu().numpy())
            eps_collected_diag.append(eval_outputs["eps_hat"].cpu().numpy())

    h_prev_all = np.concatenate(h_prev_collected, axis=0)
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

    B_est_raw = model.B.detach().cpu().numpy()
    M_est_raw = model.get_M().detach().cpu().numpy()

    # LiNGAM はラグ効果を除いた残差に適用する(h_t 直接だと「ノイズ」B h_{t-1} + eps が
    # 独立でなく仮定違反。冒頭の注意参照)。除去に使うのは構造係数 B ではなく
    # **VAR 係数** B_var = (I-M)^{-1}B: h_t = B_var h_{t-1} + (I-M)^{-1}eps なので
    # 残差はちょうど r = M r + eps の形になり LiNGAM の標準形と一致する。
    # B_var は h_hat から最小二乗で直接推定する(モデルの B_hat/M_hat に依存しない
    # 後処理にするため)。オラクル比較(2026-07-26): 構造 B で除去すると M_err 0.123、
    # VAR 係数なら 0.011。
    B_var = np.linalg.lstsq(h_prev_all, h_hat_all, rcond=None)[0]   # h_prev @ B_var ≈ h_curr
    residual_all = h_hat_all - h_prev_all @ B_var
    lingam_model = DirectLiNGAM()
    lingam_model.fit(residual_all)
    causal_order = lingam_model.causal_order_
    print(f"Estimated causal order (LiNGAM on VAR residual): {causal_order}")
    print(f"LiNGAM推定隣接行列(M_hatの直接推定値、参考):\n{lingam_model.adjacency_matrix_}")
    # LiNGAM の隣接行列そのものを M の推定として評価する(実データでは
    # 学習した M_hat と独立な第2の推定値になるため、一致度が診断に使える)
    M_lingam_direct = np.abs(np.asarray(lingam_model.adjacency_matrix_))[causal_order][:, causal_order]
    M_err_lingam_direct = float(np.abs(M_lingam_direct - M).sum())

    # 旧方式(h_t 直接)も診断として残し、適用先の違いを毎回可視化する
    lingam_naive = DirectLiNGAM()
    lingam_naive.fit(h_hat_all)
    causal_order_naive = lingam_naive.causal_order_
    print(f"[参考] 旧方式(h_hat 直接)の causal order: {causal_order_naive}")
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
        mixing_mode=cfg.mixing_mode, A2=A2, mlp_slope=cfg.mlp_slope,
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

    # 符号整合版(2026-07-31 追加): 上の B_err_mcc / M_err_mcc は成分ごとに |推定値| を取るため
    # 同定の等価類より緩く、どんな符号パターンでも通してしまう。許されるのは
    # 「i 番目を反転したら M の第 i 行と第 i 列がまとめて反転する」連動した変化だけなので、
    # 符号ベクトルを全探索して等価類の範囲でだけ合わせた誤差も併記する(こちらが厳密)。
    signed_mcc = align_signs(B_mcc_corrected, M_mcc_corrected, B, M)
    signed_lingam = align_signs(B_lingam_corrected, M_lingam_corrected, B, M)

    # SHD(構造の一致): 連続指標の B_err/M_err と対にして報告する
    shd_mcc = compute_shd(np.abs(B_mcc_corrected), np.abs(M_mcc_corrected), B, M,
                          threshold=cfg.shd_threshold)
    shd_lingam = compute_shd(np.abs(B_lingam_corrected), np.abs(M_lingam_corrected), B, M,
                             threshold=cfg.shd_threshold)

    # ゲージ補正版(2026-09-09 追加): 上の shd_mcc は置換しか補正しておらず、同定が残す
    # もう一つの自由度 D(ĥ = D P h の対角スケール)を放置したまま固定閾値で二値化している。
    # M̂[i,j] = (d_i/d_j)·M[i,j] なので、ある座標対のスケールが 2 倍ずれるだけで
    # 真値 0.2 のエッジが閾値 0.1 を割って「見落とし」になる。MCC はスケール不変なので
    # このズレは既存指標に映らない。d を推定して割り戻した版を併記する(詳細は metrics.fix_gauge)。
    # 注: これは評価の等価類を正す操作であり、学習側は一切変えていない。
    #     生の shd_mcc も従来どおり残すので、両方を並べて報告すること。
    h_true_aligned = h_flat_final
    h_est_aligned = h_hat_flat_final[mcc_dict_final["col_ind"]]
    gauge = fix_gauge(B_mcc_corrected, M_mcc_corrected, h_true_aligned, h_est_aligned)
    shd_mcc_gauged = compute_shd(np.abs(gauge["B_regauged"]), np.abs(gauge["M_regauged"]),
                                 B, M, threshold=cfg.shd_threshold)
    signed_mcc_gauged = align_signs(gauge["B_regauged"], gauge["M_regauged"], B, M)

    # 閾値スイープ: 「構造が違う」のか「切る位置が悪い」のかを分ける
    sweep_thresholds = [0.02, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3]
    sweep_raw = shd_threshold_sweep(np.abs(B_mcc_corrected), np.abs(M_mcc_corrected),
                                    B, M, sweep_thresholds)
    sweep_gauged = shd_threshold_sweep(np.abs(gauge["B_regauged"]), np.abs(gauge["M_regauged"]),
                                       B, M, sweep_thresholds)

    print("\n" + "-" * 60)
    print("比較: MCCベース置換補正 vs LiNGAMベース置換補正")
    print("-" * 60)
    print(f"{'':20s} {'B_err':>10s} {'M_err':>10s} {'合計':>10s} {'SHD_B':>7s} {'SHD_M':>7s} {'SHD計':>7s}")
    print(f"{'MCCベース':20s} {B_err_mcc:>10.4f} {M_err_mcc:>10.4f} {B_err_mcc+M_err_mcc:>10.4f}"
          f" {shd_mcc['shd_B']:>7d} {shd_mcc['shd_M']:>7d} {shd_mcc['shd_total']:>7d}")
    print(f"{'LiNGAMベース':20s} {B_err_lingam:>10.4f} {M_err_lingam:>10.4f} {B_err_lingam+M_err_lingam:>10.4f}"
          f" {shd_lingam['shd_B']:>7d} {shd_lingam['shd_M']:>7d} {shd_lingam['shd_total']:>7d}")
    print(f"{'MCC+ゲージ補正':20s} {signed_mcc_gauged['B_err']:>10.4f} {signed_mcc_gauged['M_err']:>10.4f}"
          f" {signed_mcc_gauged['sum_err']:>10.4f}"
          f" {shd_mcc_gauged['shd_B']:>7d} {shd_mcc_gauged['shd_M']:>7d} {shd_mcc_gauged['shd_total']:>7d}")

    # ゲージ比が w_inst/閾値 を下回っていれば、この補正では原理的に判定は動かない
    gauge_bound = cfg.w_inst / cfg.shd_threshold
    print(f"\nゲージ比 max(d)/min(d) = {gauge['gauge_ratio']:.3f}"
          f"(閾値判定が動きうる下限 w_inst/threshold = {gauge_bound:.2f})")
    print(f"  d = {['%.3f' % x for x in gauge['gauge_d']]}")
    if gauge["gauge_ratio"] < gauge_bound:
        print("  → 比が下限未満なので、スケール不定性では見落としを説明できない")

    print("\n閾値スイープ(SHD 合計):")
    print(f"  {'threshold':>10s} {'生':>6s} {'ゲージ補正':>10s}")
    for raw_row, g_row in zip(sweep_raw, sweep_gauged):
        print(f"  {raw_row['threshold']:>10.3f} {raw_row['shd_total']:>6d} {g_row['shd_total']:>10d}")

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
        "postprocess/shd_total_mcc": shd_mcc["shd_total"],
        "postprocess/shd_B_mcc": shd_mcc["shd_B"],
        "postprocess/shd_M_mcc": shd_mcc["shd_M"],
        "postprocess/shd_total_lingam": shd_lingam["shd_total"],
        "postprocess/shd_total_mcc_gauged": shd_mcc_gauged["shd_total"],
        "postprocess/gauge_ratio": gauge["gauge_ratio"],
    })
    wandb_run_post.finish()
    plt.close(B_lingam_fig); plt.close(M_lingam_fig); plt.close(mcc_fig)
    print("\nLiNGAM後処理が完了しました。")

    return {
        "causal_order": [int(x) for x in causal_order],
        "causal_order_naive_h": [int(x) for x in causal_order_naive],
        "mcc_col_ind": [int(x) for x in mcc_dict_final["col_ind"]],
        "noise_independence_off_diag_corr": float(off_diag_corr),
        "lingam_reliable": bool(lingam_reliable),
        "mcc_reliable": bool(mcc_reliable),
        "recommended_method": recommended,
        "B_err_lingam": float(B_err_lingam),
        "M_err_lingam": float(M_err_lingam),
        "B_err_mcc": float(B_err_mcc),
        "M_err_mcc": float(M_err_mcc),
        "final_mcc": float(mcc_dict_final["mcc"]),
        "shd_mcc": shd_mcc,
        "shd_lingam": shd_lingam,
        # ゲージ補正版(評価の等価類を正した版。生の shd_mcc と必ず並べて報告する)
        "shd_mcc_gauged": shd_mcc_gauged,
        "signed_mcc_gauged": {k: v for k, v in signed_mcc_gauged.items()
                              if k not in ("B_aligned", "M_aligned")},
        "gauge": {k: v for k, v in gauge.items()
                  if k not in ("B_regauged", "M_regauged")},
        "shd_threshold_sweep": {"raw": sweep_raw, "gauged": sweep_gauged},
        "M_err_lingam_direct": M_err_lingam_direct,
        # 符号整合版(同定の等価類の範囲だけで合わせた厳密な誤差)
        "signed_mcc": {k: v for k, v in signed_mcc.items() if k != "B_aligned" and k != "M_aligned"},
        "signed_lingam": {k: v for k, v in signed_lingam.items()
                          if k != "B_aligned" and k != "M_aligned"},
    }
