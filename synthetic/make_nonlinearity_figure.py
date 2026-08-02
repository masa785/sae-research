"""主図: 観測の非線形度に対する両手法の挙動(可逆 MLP 混合)。

横軸は「線形で説明できない分」1−R²(どんな線形写像でも説明できない分散の割合)で、
混合写像の非線形度そのものを測った値。縦軸は表現の同定(MCC)、構造復元(SHD)、
MCC ≥ 0.9 を満たした seed 数の 3 パネル。

**両手法とも真値による置換合わせを使った指標で揃えている**(片方だけオラクル補正に
ならないようにするため)。本手法だけが持つ真値不要の LiNGAM 経路は図には出さない。

先行研究の Limitation L1(「線形近似では LLM 活性化の非線形相互作用を捉えきれない」)への
回答にあたる図。`x = A2·LeakyReLU(A h; slope)` の slope を動かすと、slope=1.0 で
LeakyReLU が恒等写像になり厳密な線形(同じ混合族の中の対照条件)になるため、
**非線形性だけを動かした比較**になっている。

図中の文字列は ASCII のみ(matplotlib に CJK フォントが無い)。

使い方:
    ../.venv/bin/python make_nonlinearity_figure.py --out ../results/figures
"""

import argparse
import glob
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval_from_checkpoint import rebuild_ground_truth
from gcl_sae.config import GCLSAEConfig
from gcl_sae.data import generate_synthetic_data, nonlinear_observation

# dataviz スキルの検証済みパレット(categorical slot 1 / 2、light モード)。
# validate_palette の 5 チェックを通過済み: L 0.575/0.671、C 0.163/0.175、
# CVD ΔE 24.7(目標 8.0)、通常視 ΔE 33.6(下限 15.0)、コントラスト 4.30/3.12。
OURS = "#2a78d6"     # slot 1 (blue)
SONG = "#eb6834"     # slot 2 (orange)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#dcdcd8"

SLOPES = [("10", 1.0), ("07", 0.7), ("05", 0.5), ("03", 0.3), ("02", 0.2), ("01", 0.1)]
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results", "synthetic")


def measure_nonlinearity(slope, n=20000, seed=7):
    """真の h に対し、混合写像が線形写像でどれだけ説明できないかを測る。

    最良線形写像の残差から 1−R²(分散ベース)を返す。tanh 族の上限は 6.44%。
    """
    cfg = GCLSAEConfig.from_yaml("configs/pmd_mlp05.yaml")
    cfg.seed = 44
    B, M, A, U, dmu, dsc, A2 = rebuild_ground_truth(cfg)
    np.random.seed(seed)
    batch = generate_synthetic_data(
        B=B, M=M, A=A, U=U, num_samples=n, noise_type=cfg.noise_type,
        noise_scale=cfg.noise_scale, length=cfg.length, num_domains=cfg.num_domains,
        nonlinear_scale=cfg.nonlinear_scale, domain_mu_range=cfg.domain_mu_range,
        domain_mu=dmu, domain_scale=dsc, h0_scale=cfg.h0_scale,
        mixing_mode="mlp", A2=A2, mlp_slope=slope)
    H = batch["H"][:, -2:, :].reshape(-1, cfg.h_dim)
    X = nonlinear_observation(H, A, mixing_mode="mlp", A2=A2, mlp_slope=slope)
    W = np.linalg.lstsq(H, X, rcond=None)[0]
    resid = X - H @ W
    return float((resid ** 2).sum() / ((X - X.mean(0)) ** 2).sum())


def collect(pattern):
    """metrics.json から MCC と構造復元(SHD)を集める。

    **両手法とも真値による置換合わせ**を使った指標で揃える(`baselines.align_and_score`
    の col_ind は真の h との MCC マッチング)。本手法は MCC ベース補正、ベースラインは
    aligned がそれにあたる。本手法だけが持つ真値不要の LiNGAM 経路は別枠で扱う。
    """
    mcc, shd = [], []
    for run in sorted(glob.glob(os.path.join(RESULTS, pattern))):
        path = os.path.join(run, "metrics.json")
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            m = json.load(f)
        post = m.get("postprocess")
        if post:                              # 本手法
            mcc.append(post["final_mcc"])
            shd.append(post["shd_mcc"]["shd_total"])
        else:                                 # ベースライン
            mcc.append(m["mcc"])
            shd.append(m["aligned"]["shd_total"])
    return mcc, shd


def main():
    parser = argparse.ArgumentParser(description="非線形度に対する主図を作る")
    parser.add_argument("--out", default=None, help="出力先ディレクトリ")
    args = parser.parse_args()

    xs, series = [], {"ours": [], "song": []}
    for tag, slope in SLOPES:
        xs.append(100 * measure_nonlinearity(slope))
        for name, pat in [("ours", f"*ours_mlp{tag}_s*"), ("song", f"*song_mlp{tag}_s*")]:
            mcc, shd = collect(pat)
            assert len(mcc) == 10, f"{name} slope={slope}: {len(mcc)} runs(10 本必要)"
            series[name].append({
                "mcc": st.fmean(mcc), "sd": st.stdev(mcc),
                "hit": sum(1 for x in mcc if x >= 0.9),
                "shd": st.median(shd),
                "shd_lo": np.percentile(shd, 25), "shd_hi": np.percentile(shd, 75),
            })

    fig, (ax, ax3, ax2) = plt.subplots(1, 3, figsize=(15.4, 4.1), facecolor=SURFACE,
                                       gridspec_kw={"width_ratios": [1.25, 1.1, 1]})
    for a in (ax, ax2, ax3):
        a.set_facecolor(SURFACE)
        a.grid(True, color=GRID, linewidth=0.8, zorder=0)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(GRID)
        a.tick_params(colors=INK_SECONDARY, labelsize=9)

    # --- (a) MCC ---
    for name, color, label in [("song", SONG, "Song et al. (linear)"),
                               ("ours", OURS, "GCL-SAE (ours)")]:
        mean = np.array([s["mcc"] for s in series[name]])
        sd = np.array([s["sd"] for s in series[name]])
        ax.fill_between(xs, mean - sd, mean + sd, color=color, alpha=0.13, linewidth=0, zorder=2)
        ax.plot(xs, mean, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, label=label, zorder=3)
    ax.axhline(0.9, color=INK_SECONDARY, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(xs[-1], 0.907, "MCC = 0.9", ha="right", va="bottom",
            fontsize=8.5, color=INK_SECONDARY)
    # 直接ラベル(識別は線の色が担い、文字はインク色にする)
    ax.annotate("ours", (xs[-2], series["ours"][-2]["mcc"]), textcoords="offset points",
                xytext=(6, 9), fontsize=9.5, color=INK, weight="bold")
    ax.annotate("Song", (xs[-2], series["song"][-2]["mcc"]), textcoords="offset points",
                xytext=(6, -16), fontsize=9.5, color=INK, weight="bold")
    ax.set_xlabel("Nonlinearity of the mixing:  1 - R²  (%)\n"
                  "variance not explainable by ANY linear map",
                  fontsize=9.5, color=INK_SECONDARY)
    ax.set_ylabel("MCC  (mean ± s.d., 10 seeds)", fontsize=9.5, color=INK_SECONDARY)
    ax.set_title("(a) Latent recovery vs. mixing nonlinearity",
                 fontsize=11, color=INK, pad=8, loc="left")
    ax.set_ylim(0.55, 1.02)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="lower left")

    # --- (b) 構造復元(SHD)。中央値 + 四分位帯 ---
    # SHD は離散なので平均より中央値が素直。M は反転を 1、B は成分ごとに数える。
    for name, color, label in [("song", SONG, "Song et al. (linear)"),
                               ("ours", OURS, "GCL-SAE (ours)")]:
        med = np.array([s["shd"] for s in series[name]])
        lo = np.array([s["shd_lo"] for s in series[name]])
        hi = np.array([s["shd_hi"] for s in series[name]])
        ax3.fill_between(xs, lo, hi, color=color, alpha=0.13, linewidth=0, zorder=2)
        ax3.plot(xs, med, color=color, linewidth=2, marker="o", markersize=8,
                 markeredgecolor=SURFACE, markeredgewidth=2, label=label, zorder=3)
    ax3.annotate("ours", (xs[-2], series["ours"][-2]["shd"]), textcoords="offset points",
                 xytext=(-4, -20), fontsize=9.5, color=INK, weight="bold")
    ax3.annotate("Song", (xs[-3], series["song"][-3]["shd"]), textcoords="offset points",
                 xytext=(6, 6), fontsize=9.5, color=INK, weight="bold")
    ax3.set_xlabel("1 - R²  (%)", fontsize=9.5, color=INK_SECONDARY)
    ax3.set_ylabel("SHD  (median, IQR band; lower is better)", fontsize=9.5, color=INK_SECONDARY)
    ax3.set_title("(b) Structure recovery vs. mixing nonlinearity",
                  fontsize=11, color=INK, pad=8, loc="left")
    ax3.set_ylim(bottom=-0.3)

    # --- (c) MCC >= 0.9 を満たした seed 数 ---
    width = 1.6
    idx = np.arange(len(xs)) * 5.0
    for k, (name, color) in enumerate([("song", SONG), ("ours", OURS)]):
        counts = [s["hit"] for s in series[name]]
        ax2.bar(idx + (k - 0.5) * (width + 0.25), counts, width, color=color,
                zorder=3, linewidth=2, edgecolor=SURFACE)
        for i, c in enumerate(counts):
            ax2.text(idx[i] + (k - 0.5) * (width + 0.25), c + 0.25, str(c),
                     ha="center", fontsize=8.5, color=INK)
    ax2.set_xticks(idx)
    ax2.set_xticklabels([f"{x:.1f}" if x >= 10 else f"{x:.2f}" for x in xs])
    ax2.set_xlabel("1 - R²  (%)", fontsize=9.5, color=INK_SECONDARY)
    ax2.set_ylabel("seeds with MCC ≥ 0.9  (of 10)", fontsize=9.5, color=INK_SECONDARY)
    ax2.set_title("(c) How many seeds are identified", fontsize=11, color=INK, pad=8, loc="left")
    ax2.set_ylim(0, 11.4)
    ax2.set_yticks([0, 2, 4, 6, 8, 10])

    fig.tight_layout()
    out_dir = args.out or os.path.join(os.path.dirname(RESULTS), "figures")
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"fig_nonlinearity.{ext}")
        fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
        print(f"[saved] {path}")
    plt.close(fig)

    print("\n1-R^2 (%) :", [round(x, 3) for x in xs])
    for name in ("song", "ours"):
        print(f"{name:5s} MCC   :", [f"{d['mcc']:.4f}±{d['sd']:.4f}" for d in series[name]])
        print(f"{name:5s} >=0.9 :", [d["hit"] for d in series[name]])
        print(f"{name:5s} SHD   :", [d["shd"] for d in series[name]])


if __name__ == "__main__":
    main()
