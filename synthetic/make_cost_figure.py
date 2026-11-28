"""計算量の図: 非線形化しても Jacobian のコストを払っていないことを示す。

`measure_cost.py` が出す `results/figures/cost_scaling_fairjac_cpu.json` を読んで
(a) 1 ステップの時間、(b) メモリ増分 を次元に対して両対数で描く。

先行研究の Limitation L1 は「bounded nonlinearity を**計算可能性を保ったまま**導入する」
なので、非線形化しただけでなく計算量を壊していないことまで示して初めて答えになる。
jacobian の曲線は本手法にも Song にも存在しない項で、「線形化しなければ払っていたはずの
コスト」の参照線。**サンプルごとの ∂x/∂h を学習と同じバッチ本数だけ求める公平版**で測る
(2026-08-02 版は交差ブロックまで作る素朴実装 × 64 本固定で、両方向に不公平だった)。

図中の文字列は ASCII のみ(matplotlib に CJK フォントが無い)。

使い方:
    ../.venv/bin/python make_cost_figure.py
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# dataviz スキルの検証済みパレット(categorical slot 1/2/3、light)。
# 移植した validate_palette の 5 チェックを通過: L 0.575/0.671/0.669、
# C 0.163/0.175/0.141、隣接 CVD 最悪 ΔE 26.5 / 10.0(目標 8.0)、
# 通常視 ΔE 33.6 / 27.6(下限 15.0)。aqua はコントラスト 2.74 の WARN なので
# **直接ラベルを必ず置く**(色だけに識別を担わせない)。
COLORS = {"ours": "#2a78d6", "song": "#eb6834", "jacobian": "#1baf7a"}
LABELS = {"ours": "GCL-SAE (ours)", "song": "Song et al. (linear)",
          "jacobian": "Jacobian only (what nonlinear CRL needs)"}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#dcdcd8"


def main():
    ap = argparse.ArgumentParser(description="計算量スケーリングの図を作る")
    ap.add_argument("--json", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = args.json or os.path.join(root, "results", "figures", "cost_scaling_fairjac_cpu.json")
    with open(path) as f:
        rows = json.load(f)

    data = {}
    for r in rows:
        if r.get("status", "ok") != "ok":      # OOM / エラーの条件は線に載せない
            continue
        r.setdefault("mem_mb", r["rss_delta_mb"])
        data.setdefault(r["method"], []).append(r)
    for v in data.values():
        v.sort(key=lambda r: r["d"])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), facecolor=SURFACE)
    for a in (ax, ax2):
        a.set_facecolor(SURFACE)
        a.grid(True, color=GRID, linewidth=0.8, zorder=0, which="both")
        a.set_axisbelow(True)
        a.set_xscale("log", base=2)
        a.set_yscale("log")
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(GRID)
        a.tick_params(colors=INK_SECONDARY, labelsize=9)
        a.set_xlabel("Latent / observed dimension  d", fontsize=9.5, color=INK_SECONDARY)

    for key, panel, field, scale in [("time", ax, "sec_per_step", 1e3),
                                     ("mem", ax2, "mem_mb", 1.0)]:
        for name in ("jacobian", "song", "ours"):
            if name not in data:
                continue
            xs = [r["d"] for r in data[name]]
            ys = [r[field] * scale for r in data[name]]
            panel.plot(xs, ys, color=COLORS[name], linewidth=2, marker="o", markersize=8,
                       markeredgecolor=SURFACE, markeredgewidth=2,
                       label=LABELS[name], zorder=3)
            # 直接ラベル(aqua はコントラスト WARN なので色だけに頼らない)
            # song は ours とほぼ重なるので下側に逃がす
            dy = -18 if name == "song" else 10
            panel.annotate(name, (xs[-1], ys[-1]), textcoords="offset points",
                           xytext=(-8, dy), ha="right", fontsize=9.5,
                           color=INK, weight="bold")

    ax.set_ylabel("Time per training step  (ms)", fontsize=9.5, color=INK_SECONDARY)
    ax.set_title("(a) Compute per step", fontsize=11, color=INK, pad=8, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")

    ax2.set_ylabel("Memory above the bare interpreter  (MB)",
                   fontsize=9.5, color=INK_SECONDARY)
    ax2.set_title("(b) Peak memory", fontsize=11, color=INK, pad=8, loc="left")

    # 一番効く一言を図に入れる: 最大次元での比。
    if {"ours", "jacobian"} <= data.keys():
        d = data["ours"][-1]["d"]
        ratio = data["jacobian"][-1]["mem_mb"] / data["ours"][-1]["mem_mb"]
        ax2.text(0.03, 0.95, f"at d={d}: the Jacobian alone needs {ratio:.0f}x\n"
                 f"the memory of our whole training step",
                 transform=ax2.transAxes, ha="left", va="top", fontsize=9, color=INK)

    fig.tight_layout()
    out_dir = args.out or os.path.dirname(path)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(out_dir, f"fig_cost.{ext}")
        fig.savefig(p, dpi=200, facecolor=SURFACE, bbox_inches="tight")
        print(f"[saved] {p}")
    plt.close(fig)

    print("\n最大次元での比:")
    if "song" in data and "ours" in data:
        print(f"  時間 ours/song   = {data['ours'][-1]['sec_per_step'] / data['song'][-1]['sec_per_step']:.2f}x")
    if "jacobian" in data and "ours" in data:
        print(f"  時間 jacobian/ours = {data['jacobian'][-1]['sec_per_step'] / data['ours'][-1]['sec_per_step']:.2f}x")
        print(f"  メモリ jacobian/ours = {data['jacobian'][-1]['mem_mb'] / data['ours'][-1]['mem_mb']:.2f}x")


if __name__ == "__main__":
    main()
