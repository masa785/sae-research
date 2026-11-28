"""原論文 (arXiv:2509.23323) Figure 3 と同形式の図を、学習済みチェックポイントから生成する。

原論文の合成データ実験(付録 A.3.1 固定構造実験)は**数値表を持たず**、
真値 B / 推定 B̂ / 真値 M / 推定 M̂ / 相関係数行列の 5 パネルを可視化して
「正確に復元できている」と主張している(Figure 3)。同じ形式の図を出して
定性的に並べられるようにするためのスクリプト。

定量は本リポジトリ独自の指標(MCC / B_err / M_err / SHD)で `aggregate.py` から出す。

使い方:
    ../.venv/bin/python make_paper_figure.py ../results/synthetic/<run_dir>
    ../.venv/bin/python make_paper_figure.py '../results/synthetic/*sp1e3_100k_s4*' --out-dir ../results/figures

置換は MCC ベース(真の h との対応)で補正する。実データでは使えない補正だが、
原論文の図も真値と並べる前提なので同じ土俵。LiNGAM ベース補正版が必要なら --lingam を付ける。

**符号は等価類の範囲で合わせる**(2026-07-31 の評価規約、`align_signs`)。置換を直した後に
残る自由度は符号ベクトルの連動した反転だけで、旧版のように成分ごとに |推定値| を取ると
等価類より緩くなる(どんな符号パターンでも真値に合って見える)。図に表示するのは
符号整合後の**符号付きの値**で、見出しに選ばれた符号ベクトル s も出す。
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from eval_from_checkpoint import rebuild_ground_truth
from gcl_sae.config import GCLSAEConfig
from gcl_sae.data import generate_synthetic_data
from gcl_sae.metrics import align_signs, compute_shd
from gcl_sae.model import OvercompleteTemporalCausalGCLSAE
from utils import compute_mcc


def labels_t(m):
    """現在時刻の潜在変数ラベル $z_{t,i}$。"""
    return [f"$z_{{t,{i+1}}}$" for i in range(m)]


def labels_prev(m):
    """1 時刻前のラベル $z_{t-1,j}$。**B は h_{t-1} → h_t なので列はこちら**。"""
    return [f"$z_{{t-1,{j+1}}}$" for j in range(m)]


def labels_hat(m):
    """推定側のラベル $\hat{z}_{t,i}$。"""
    return [f"$\hat{{z}}_{{t,{i+1}}}$" for i in range(m)]


def _panel(ax, mat, title, vmin=0.0, vmax=1.0, labels=None):
    im = ax.imshow(mat, cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10, pad=6)
    n = mat.shape[0]
    ticks = np.arange(n)
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    if labels is not None:
        ax.set_xticklabels(labels[1], fontsize=7)
        ax.set_yticklabels(labels[0], fontsize=7)
    else:
        ax.set_xticklabels([f"$z_{{t,{i+1}}}$" for i in range(n)], fontsize=7)
        ax.set_yticklabels([f"$z_{{t,{i+1}}}$" for i in range(n)], fontsize=7)
    for i in range(n):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v < 0.6 * vmax else "black")
    return im


def estimate_matrices(run_dir, use_lingam=False, eval_seed=12345):
    """チェックポイントから (真値, 置換+符号整合した推定値, 指標) を作る。

    `make_paper_figure` と `make_compare_figure` の共通部分。評価規約は現行に揃える:
    置換は MCC ベース、符号は `align_signs`(等価類の範囲だけ)、SHD は絶対値で判定。

    Returns: dict(B, M, B_c, M_c, cc, cc_true, mcc, shd, b_err, m_err,
                  b_err_abs, m_err_abs, signs, h_dim)
    """
    ckpt = torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu", weights_only=False)
    cfg = GCLSAEConfig.from_dict(ckpt["config"])
    B, M, A, U, domain_mu, domain_scale, A2 = rebuild_ground_truth(cfg)

    model = OvercompleteTemporalCausalGCLSAE(
        x_dim=cfg.x_dim, h_dim=cfg.h_dim, z_dim=cfg.z_dim, U=U, num_domains=cfg.num_domains,
        hidden_dim=cfg.hidden_dim, topk=cfg.topk, M_mask=cfg.M_mask, M_scale=cfg.M_scale,
        gcl_score_form=cfg.gcl_score_form, gcl_neg_resample=cfg.gcl_neg_resample,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    np.random.seed(eval_seed); torch.manual_seed(eval_seed)
    batch = generate_synthetic_data(
        B=B, M=M, A=A, U=U, num_samples=5000,
        noise_type=cfg.noise_type, noise_scale=cfg.noise_scale, length=cfg.length,
        num_domains=cfg.num_domains, nonlinear_scale=cfg.nonlinear_scale,
        domain_mu_range=cfg.domain_mu_range,
        domain_mu=domain_mu, domain_scale=domain_scale, h0_scale=cfg.h0_scale,
        mixing_mode=cfg.mixing_mode, A2=A2, mlp_slope=cfg.mlp_slope)
    X = torch.tensor(batch["X"][:, -2:, :], dtype=torch.float32)
    Uu = torch.tensor(batch["u"], dtype=torch.long)
    with torch.no_grad():
        out = model(X, Uu)
    H_true = batch["H"][:, -2:, :]
    H_hat = out["h_hat"].numpy()

    h_dim = cfg.h_dim
    mcc = compute_mcc(H_true.reshape(-1, h_dim).T, H_hat.reshape(-1, h_dim).T,
                      dict_size=h_dim, return_dict=True)
    idx = mcc["col_ind"]

    B_est = model.B.detach().numpy()
    M_est = model.get_M().detach().numpy()
    if use_lingam:
        from lingam import DirectLiNGAM
        h_prev, h_curr = H_hat[:, 0, :], H_hat[:, 1, :]
        B_var = np.linalg.lstsq(h_prev, h_curr, rcond=None)[0]
        lm = DirectLiNGAM(); lm.fit(h_curr - h_prev @ B_var)
        idx = np.asarray(lm.causal_order_)
    B_p = B_est[idx][:, idx]
    M_p = M_est[idx][:, idx]

    # 符号整合(2026-07-31 の評価規約)。同定可能性が言うのは ĥ = D P h までなので、
    # 置換を直したあとに残る自由度は符号ベクトル s ∈ {±1}^m の**連動した**反転だけ。
    # 旧版はここで成分ごとに |推定値| を取っており、等価類より緩い表示になっていた
    # (どんな符号パターンでも真値に合って見えてしまう)。
    signed = align_signs(B_p, M_p, B, M)
    B_c, M_c = signed["B_aligned"], signed["M_aligned"]
    b_err, m_err = signed["B_err"], signed["M_err"]
    b_err_abs = float(np.abs(np.abs(B_p) - B).sum())
    m_err_abs = float(np.abs(np.abs(M_p) - M).sum())

    # SHD は符号を見ない(エッジの有無だけ)ので従来どおり絶対値で判定する
    shd = compute_shd(np.abs(B_p), np.abs(M_p), B, M, threshold=cfg.shd_threshold)

    cc = mcc["cc"][:, mcc["col_ind"]]   # 対角が一致ペアの相関になるよう並べ替え

    # 参照パネル: 真の潜在変数どうしの相関。burn-in(length>1)で h が定常に近づくと
    # 成分間相関が育つ(現行プロトコルで 0.52-0.73)。(e) の非対角はこれを引き継ぐので、
    # 推定の質が悪いわけではないことを示すために並べる。原論文は length=1 で
    # h_0 が独立なため、同じ図でも非対角がほぼ 0 になる。
    h_flat = H_true.reshape(-1, h_dim)
    cc_true = np.abs(np.corrcoef(h_flat.T))

    return {"B": B, "M": M, "B_c": B_c, "M_c": M_c, "cc": cc, "cc_true": cc_true,
            "mcc": mcc, "shd": shd, "b_err": b_err, "m_err": m_err,
            "b_err_abs": b_err_abs, "m_err_abs": m_err_abs,
            "signs": signed["signs"], "h_dim": h_dim}


def build_figure(run_dir, use_lingam=False, out_dir=None, eval_seed=12345):
    est = estimate_matrices(run_dir, use_lingam=use_lingam, eval_seed=eval_seed)
    B, M, B_c, M_c = est["B"], est["M"], est["B_c"], est["M_c"]
    cc, cc_true, mcc, shd = est["cc"], est["cc_true"], est["mcc"], est["shd"]
    b_err, m_err = est["b_err"], est["m_err"]
    b_err_abs, m_err_abs = est["b_err_abs"], est["m_err_abs"]
    signed = {"signs": est["signs"]}
    h_dim = est["h_dim"]

    lt, lp, lh = labels_t(h_dim), labels_prev(h_dim), labels_hat(h_dim)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2))
    # 上段 = 時間遅れ B(列は 1 時刻前)、下段 = 瞬時 M(両軸とも同時刻)
    _panel(axes[0][0], B, "(a) Ground Truth $B$  ($z_{t-1}\\to z_t$)", labels=(lt, lp))
    _panel(axes[0][1], B_c, r"(b) Estimated $\hat{B}$", labels=(lt, lp))
    im = _panel(axes[0][2], cc, "(c) Correlation: true vs estimated (MCC)", labels=(lt, lh))
    _panel(axes[1][0], M, "(d) Ground Truth $M$  ($z_t\\to z_t$)", labels=(lt, lt))
    _panel(axes[1][1], M_c, r"(e) Estimated $\hat{M}$", labels=(lt, lt))
    _panel(axes[1][2], cc_true, "(f) Reference: corr among true $z_t$", labels=(lt, lt))
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)

    tag = os.path.basename(run_dir)
    signs = "".join("+" if v > 0 else "-" for v in signed["signs"])
    fig.suptitle(
        f"{tag}    MCC = {mcc['mcc']:.4f}   "
        f"$B_{{err}}$ = {b_err:.3f}   $M_{{err}}$ = {m_err:.3f}   SHD = {shd['shd_total']}"
        # matplotlib に CJK フォントが無いので図中の文字列は ASCII に限る
        + f"   (sign-aligned, s = {signs})"
        + ("   (LiNGAM-based permutation)" if use_lingam else "   (MCC-based permutation)"),
        fontsize=9, y=0.98)

    out_dir = out_dir or run_dir
    os.makedirs(out_dir, exist_ok=True)
    suffix = "_lingam" if use_lingam else ""
    path = os.path.join(out_dir, f"paper_figure3_{tag}{suffix}.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {path}  MCC={mcc['mcc']:.4f} B_err={b_err:.3f} M_err={m_err:.3f} "
          f"SHD={shd['shd_total']}  signs={signs}"
          f"  (絶対値評価なら B_err={b_err_abs:.3f} M_err={m_err_abs:.3f})")
    return path


def main():
    parser = argparse.ArgumentParser(description="原論文 Figure 3 形式の図を生成する")
    parser.add_argument("run_dirs", nargs="+", help="results/synthetic 配下のランディレクトリ(glob 可)")
    parser.add_argument("--lingam", action="store_true",
                        help="置換を LiNGAM ベースにする(真の h を使わない補正)")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    dirs = []
    for pattern in args.run_dirs:
        dirs.extend(sorted(glob.glob(pattern)) or [pattern])
    for run_dir in dirs:
        if not os.path.isfile(os.path.join(run_dir, "model.pt")):
            print(f"[skip] model.pt が無い: {run_dir}")
            continue
        build_figure(run_dir, use_lingam=args.lingam, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
