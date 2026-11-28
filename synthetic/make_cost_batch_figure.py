"""計算量の図(バッチ軸 × デバイス): Jacobian だけがバッチに比例して膨らむことを示す。

`measure_cost.py --batches ...` が出す `cost_scaling_batch_{cpu,mps}.json` を読み、
バッチサイズに対する (a) 1 ステップの時間、(b) メモリを両対数で描く。上段 CPU / 下段 GPU。

**なぜバッチ軸が要るか**: 非線形 CRL が要求するのは*サンプルごとの* ∂x/∂h なので、
Jacobian のコストはバッチに比例する。次元だけ振っているとこの軸を見落とす。
先行研究(Song)は GPU の図を出しているので、CPU だけの数値では土俵が違う。

**2 本の Jacobian 線**:
- `jacobian`      : サンプルごとの (x_dim, h_dim) を vmap で並べた**公平な**参照線。
- `jacobian_full` : バッチ全体を 1 つの関数として (B, x, B, h) を作る素朴な実装。
  交差ブロックは恒等的にゼロなので、**メモリをバッチ倍だけ過大に見積もる**。
  2026-08-02 の図はこちらで測っていたため、参照線が不当に重かった。比較用に残す。

OOM で落ちた条件は線を打ち切り、× 印と注記で示す(落ちること自体が結果)。

図中の文字列は ASCII のみ(matplotlib に CJK フォントが無い)。

使い方:
    ../.venv/bin/python make_cost_batch_figure.py
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# make_cost_figure.py と同じ検証済みパレット(色の意味を図をまたいで固定する)
COLORS = {"ours": "#2a78d6", "song": "#eb6834",
          "jacobian": "#1baf7a", "jacobian_full": "#1baf7a"}
LABELS = {"ours": "GCL-SAE (ours)", "song": "Song et al. (linear)",
          "jacobian": "Jacobian only, per-sample (fair)",
          "jacobian_full": "Jacobian, naive batched (2026-08-02 figure)"}
STYLE = {"ours": "-", "song": "-", "jacobian": "-", "jacobian_full": "--"}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#dcdcd8"
DEVICE_TITLE = {"cpu": "CPU", "mps": "GPU (Apple MPS)", "cuda": "GPU (CUDA)"}


def load(path):
    with open(path) as f:
        rows = json.load(f)
    ok, bad = {}, {}
    for r in rows:
        if r.get("status", "ok") == "ok":
            r.setdefault("mem_mb", r["rss_delta_mb"])
            ok.setdefault(r["method"], []).append(r)
        else:
            bad.setdefault(r["method"], []).append(r)
    for v in ok.values():
        v.sort(key=lambda r: r["batch"])
    for v in bad.values():
        v.sort(key=lambda r: r["batch"])
    return ok, bad


def main():
    ap = argparse.ArgumentParser(description="バッチ軸 × デバイスの計算量図を作る")
    ap.add_argument("--devices", default="cpu,mps")
    ap.add_argument("--dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = args.dir or os.path.join(root, "results", "figures")
    devices = [x for x in args.devices.split(",")
               if os.path.exists(os.path.join(d, f"cost_scaling_batch_{x}.json"))]
    if not devices:
        raise SystemExit("cost_scaling_batch_*.json が無い。先に measure_cost.py を回すこと")

    fig, axes = plt.subplots(len(devices), 2, figsize=(11.2, 4.2 * len(devices)),
                             facecolor=SURFACE, squeeze=False)
    for row, dev in enumerate(devices):
        ok, bad = load(os.path.join(d, f"cost_scaling_batch_{dev}.json"))
        for col, (field, scale, ylabel) in enumerate([
                ("sec_per_step", 1e3, "Time per training step  (ms)"),
                ("mem_mb", 1.0, "Memory  (MB)")]):
            a = axes[row][col]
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
            a.set_xlabel("Batch size", fontsize=9.5, color=INK_SECONDARY)
            a.set_ylabel(ylabel, fontsize=9.5, color=INK_SECONDARY)

            for name in ("jacobian_full", "jacobian", "song", "ours"):
                if name not in ok:
                    continue
                xs = [r["batch"] for r in ok[name]]
                ys = [r[field] * scale for r in ok[name]]
                a.plot(xs, ys, color=COLORS[name], linewidth=2, linestyle=STYLE[name],
                       marker="o", markersize=7, markeredgecolor=SURFACE,
                       markeredgewidth=2, label=LABELS[name], zorder=3)
                # 直接ラベル。ours と jac(fair) は終端が接近するので上下に逃がす
                dy = {"ours": 11, "jacobian": -17, "song": -17, "jacobian_full": 11}[name]
                a.annotate(name.replace("jacobian_full", "jac (naive)")
                           .replace("jacobian", "jac (fair)"),
                           (xs[-1], ys[-1]), textcoords="offset points",
                           xytext=(-6, dy), ha="right",
                           fontsize=9, color=INK, weight="bold")
                # OOM で打ち切られた最初の点を × で示す
                if name in bad and bad[name]:
                    a.plot([bad[name][0]["batch"]], [ys[-1]], marker="x", markersize=11,
                           color=COLORS[name], markeredgewidth=2.5, zorder=4)
                    a.annotate("OOM", (bad[name][0]["batch"], ys[-1]),
                               textcoords="offset points", xytext=(4, -4), fontsize=8.5,
                               color=INK_SECONDARY)

            title = f"({'ab'[col]}{row + 1}) {DEVICE_TITLE.get(dev, dev)} — " \
                    f"{'time' if col == 0 else 'memory'} vs batch  (d=32)"
            a.set_title(title, fontsize=11, color=INK, pad=8, loc="left")
            if row == 0 and col == 0:
                a.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")

    fig.tight_layout()
    out_dir = args.out or d
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(out_dir, f"fig_cost_batch.{ext}")
        fig.savefig(p, dpi=200, facecolor=SURFACE, bbox_inches="tight")
        print(f"[saved] {p}")
    plt.close(fig)

    # 図の外に、主張に使う比を数値で出す
    for dev in devices:
        ok, bad = load(os.path.join(d, f"cost_scaling_batch_{dev}.json"))
        print(f"\n[{dev}] 最大バッチでの比")
        if "ours" in ok:
            base = ok["ours"][-1]
            print(f"  ours: batch={base['batch']} {base['sec_per_step'] * 1e3:.2f} ms "
                  f"/ {base['mem_mb']:.1f} MB")
            for name in ("song", "jacobian", "jacobian_full"):
                if name not in ok:
                    continue
                r = ok[name][-1]
                if r["batch"] != base["batch"]:
                    print(f"  {name}: batch={r['batch']} で打ち切り "
                          f"(以降 OOM: {[b['batch'] for b in bad.get(name, [])]})")
                    continue
                print(f"  {name}/ours: 時間 {r['sec_per_step'] / base['sec_per_step']:.2f}x  "
                      f"メモリ {r['mem_mb'] / base['mem_mb']:.2f}x")


if __name__ == "__main__":
    main()
