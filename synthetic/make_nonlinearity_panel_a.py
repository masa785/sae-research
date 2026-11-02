"""主図のパネル (a) のみを単体図として出す(スライド・卒論本文への貼り込み用)。

`make_nonlinearity_figure.py` の (a) と同じデータ・同じ配色だが、以下が違う:
  - パネル番号つきタイトルを出さない(単体図なのでキャプションで書く)
  - 線に直接つけていた "ours" / "Song" のラベルを出さない
  - 凡例を日本語(従来手法 / 提案手法)にする

日本語を含むため Hiragino Sans を明示指定する(matplotlib 既定の DejaVu Sans は CJK 無し)。

使い方:
    ../.venv/bin/python make_nonlinearity_panel_a.py --out ../results/figures
"""

import argparse
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_nonlinearity_figure import (
    GRID, INK, INK_SECONDARY, OURS, SLOPES, SONG, SURFACE,
    collect, measure_nonlinearity,
)

JP_FONT = ["Hiragino Sans", "Arial Unicode MS", "DejaVu Sans"]


def main():
    parser = argparse.ArgumentParser(description="非線形度に対する主図のパネル (a) 単体")
    parser.add_argument("--out", default=None, help="出力先ディレクトリ")
    parser.add_argument("--name", default="fig_nonlinearity_a", help="出力ファイル名(拡張子なし)")
    args = parser.parse_args()

    matplotlib.rcParams["font.family"] = JP_FONT
    matplotlib.rcParams["axes.unicode_minus"] = False
    # 既定の Type3 埋め込みは CJK グリフ名を ASCII にできず PDF 保存が落ちるため TrueType にする
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42

    xs, series = [], {"ours": [], "song": []}
    for tag, slope in SLOPES:
        xs.append(100 * measure_nonlinearity(slope))
        for name, pat in [("ours", f"*ours_mlp{tag}_s*"), ("song", f"*song_mlp{tag}_s*")]:
            mcc, _ = collect(pat)
            assert len(mcc) == 10, f"{name} slope={slope}: {len(mcc)} runs(10 本必要)"
            series[name].append({"mcc": st.fmean(mcc), "sd": st.stdev(mcc)})

    fig, ax = plt.subplots(figsize=(6.2, 4.1), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)

    for name, color, label in [("song", SONG, "従来手法"), ("ours", OURS, "提案手法")]:
        mean = np.array([s["mcc"] for s in series[name]])
        sd = np.array([s["sd"] for s in series[name]])
        ax.fill_between(xs, mean - sd, mean + sd, color=color, alpha=0.13, linewidth=0, zorder=2)
        ax.plot(xs, mean, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, label=label, zorder=3)
    ax.axhline(0.9, color=INK_SECONDARY, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(xs[-1], 0.907, "MCC = 0.9", ha="right", va="bottom",
            fontsize=8.5, color=INK_SECONDARY)
    ax.set_xlabel("1 - R²  (%)", fontsize=9.5, color=INK_SECONDARY)
    ax.set_ylabel("MCC", fontsize=9.5, color=INK_SECONDARY)
    ax.set_ylim(0.55, 1.02)
    ax.legend(frameon=False, fontsize=10.5, labelcolor=INK, loc="lower left")

    fig.tight_layout()
    out_dir = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "figures")
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"{args.name}.{ext}")
        fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
        print(f"[saved] {path}")
    plt.close(fig)

    print("\n1-R^2 (%) :", [round(x, 3) for x in xs])
    for name in ("song", "ours"):
        print(f"{name:5s} MCC   :", [f"{d['mcc']:.4f}±{d['sd']:.4f}" for d in series[name]])


if __name__ == "__main__":
    main()
