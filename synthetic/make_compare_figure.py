"""同一条件・同一 seed で本手法と先行研究(Song)の推定行列を並べた図。

原論文 Figure 3 は「自分たちの仮定が成り立つ条件で綺麗に復元できる」ことを示す図なので、
こちらが同じ形式で 1 枚だけ出しても「復元できました」以上の意味を持たない。
**同じデータで一方は崩れる**ことを見せるのが本研究の主張(非線形観測下での同定)に直結する。

- 本手法はチェックポイントから再評価する(`make_paper_figure.estimate_matrices`)。
- Song 側は**チェックポイントを保存していない**が、`baseline_song.py` が `metrics.json` に
  推定行列 (`B_est` / `M_est`) を残しているので、**再学習なしで**同じ図に載せられる。
- 既定は `aligned`(置換 + 成分スケール補正)= **ベースラインに有利な側**の数値を使う。
  比較で自分に有利な方に倒さないため。`--scale-mode raw` で置換のみにもできる。
- 符号は両手法とも `align_signs` で等価類の範囲だけ合わせる(2026-07-31 の評価規約)。

図中の文字列は ASCII のみ(matplotlib に CJK フォントが無い)。

使い方:
    ../.venv/bin/python make_compare_figure.py \
        --ours '../results/synthetic/*ours_mlp03_s44' \
        --song '../results/synthetic/*songbsp_mlp03_s44' \
        --note '1-R^2 = 28.07% (invertible MLP mixing)' --out ../results/figures
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gcl_sae.metrics import align_signs, compute_shd
from make_paper_figure import _panel, estimate_matrices


def load_song(run_dir, B_true, M_true, scale_mode="aligned", threshold=0.1):
    """Song 側の推定行列を metrics.json から読み、本手法と同じ評価規約に揃える。"""
    with open(os.path.join(run_dir, "metrics.json")) as f:
        m = json.load(f)
    if "method" not in m:
        raise SystemExit(f"Song の出力ではない: {run_dir}")
    part = m[scale_mode]
    B_est = np.asarray(part["B_est"], dtype=np.float64)
    M_est = np.asarray(part["M_est"], dtype=np.float64)
    signed = align_signs(B_est, M_est, B_true, M_true)
    shd = compute_shd(np.abs(B_est), np.abs(M_est), B_true, M_true, threshold=threshold)
    return {"B_c": signed["B_aligned"], "M_c": signed["M_aligned"],
            "b_err": signed["B_err"], "m_err": signed["M_err"],
            "mcc": m["mcc"], "shd": shd, "seed": m.get("seed"),
            "scale_mode": scale_mode}


def build(ours_dir, song_dir, note=None, out_dir=None, scale_mode="aligned"):
    est = estimate_matrices(ours_dir)
    B, M = est["B"], est["M"]
    song = load_song(song_dir, B, M, scale_mode=scale_mode)

    fig, axes = plt.subplots(1, 6, figsize=(20, 3.4))
    _panel(axes[0], B, "(a) Ground Truth $B$")
    _panel(axes[1], est["B_c"], r"(b) $\hat{B}$ — GCL-SAE (ours)")
    _panel(axes[2], song["B_c"], r"(c) $\hat{B}$ — Song et al.")
    _panel(axes[3], M, "(d) Ground Truth $M$")
    _panel(axes[4], est["M_c"], r"(e) $\hat{M}$ — GCL-SAE (ours)")
    im = _panel(axes[5], song["M_c"], r"(f) $\hat{M}$ — Song et al.")
    fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01)

    head = note + "    " if note else ""
    fig.suptitle(
        f"{head}same data, same seed"
        f"      ours: MCC = {est['mcc']['mcc']:.4f}, SHD = {est['shd']['shd_total']}, "
        f"$B_{{err}}+M_{{err}}$ = {est['b_err'] + est['m_err']:.3f}"
        f"      Song: MCC = {song['mcc']:.4f}, SHD = {song['shd']['shd_total']}, "
        f"$B_{{err}}+M_{{err}}$ = {song['b_err'] + song['m_err']:.3f}"
        f"   ({scale_mode} scaling for the baseline)",
        fontsize=9, y=1.02)

    tag = os.path.basename(ours_dir).split("_", 2)[-1]
    out_dir = out_dir or os.path.dirname(ours_dir)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"compare_ours_song_{tag}.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {path}\n"
          f"  ours: MCC={est['mcc']['mcc']:.4f} SHD={est['shd']['shd_total']} "
          f"sum_err={est['b_err'] + est['m_err']:.3f}\n"
          f"  song: MCC={song['mcc']:.4f} SHD={song['shd']['shd_total']} "
          f"sum_err={song['b_err'] + song['m_err']:.3f}")
    return path


def one(pattern):
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise SystemExit(f"該当ディレクトリなし: {pattern}")
    if len(hits) > 1:
        raise SystemExit(f"複数該当する(1 つに絞ること): {hits}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser(description="本手法と Song を同一条件で並べた図")
    ap.add_argument("--ours", required=True, help="本手法のランディレクトリ(glob 可、1 件に絞る)")
    ap.add_argument("--song", required=True, help="Song のランディレクトリ(同上)")
    ap.add_argument("--note", default=None, help="図の見出しに入れる条件(ASCII)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--scale-mode", default="aligned", choices=["aligned", "raw"],
                    help="Song 側のスケール補正。既定 aligned はベースラインに有利な側")
    args = ap.parse_args()

    ours, song = one(args.ours), one(args.song)
    s_ours = os.path.basename(ours).rsplit("_s", 1)[-1]
    s_song = os.path.basename(song).rsplit("_s", 1)[-1]
    if s_ours != s_song:
        print(f"[warn] seed が違う: ours s{s_ours} / song s{s_song}")
    build(ours, song, note=args.note, out_dir=args.out, scale_mode=args.scale_mode)


if __name__ == "__main__":
    main()
