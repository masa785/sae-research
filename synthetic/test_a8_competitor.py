"""A8(構造最小性)の役割を、競合解を全列挙して目的関数の側から検証する。

## なぜこの形で検証するのか

「A8 を破った真値で学習して劣化するか」は同定可能性の検証になっていない。同定可能性は
損失の大域最適解の話であって、SGD がどこに着地するかとは別問題だから。A8 が破れていても
初期化のバイアスで真の解に落ちることは普通にあり、劣化しなくても何も言えない。

そこで**競合解そのものを構成して目的関数の値を真値と比べる**。これなら学習の経路に
依存しない。系統的な競合クラスは部分縮約 W = (I - M_sub)^{-1} で、潜在変数の座標変換
h' = W^{-1} h に対応する:

    (I - M) h_t = B h_{t-1} + eps
    => (I - M) W h'_t = B W h'_{t-1} + eps

対角を 1 に正規化する行スケール D = diag(1/diag((I-M)W)) を掛けて

    M' = I - D (I - M) W,   B' = D B W,   eps' = D eps

**eps' = D eps は成分ごとのスケール変更なので独立性もドメイン変調も保たれる**。つまり
GCL 項と KL 項は競合解を排除できず、**排除できるのはスパース性と非巡回性だけ**になる。

## 検証する主張

A8 は理論上 ||S||_0(サポート数)で述べられているが、**実装の罰則は L1**。両者が
食い違えば「理論では同定できるが実装では選べない」ことが起こりうる。そこで各競合について

    L0: ||S W||_0 と ||S||_0        — A8 そのもの
    L1: ||M'||_1 + ||B'||_1 と真値  — 実際に最適化している量
    巡回性: M' が巡回を作るか        — notears 罰則が効くか

を並べて、**目的関数が真値を厳密に選ぶか**を判定する。

使い方:
    ../.venv/bin/python test_a8_competitor.py
"""

import itertools

import numpy as np

from gcl_sae.data import make_true_matrices
from gcl_sae.identifiability import check_a8_structural_minimality

TOL = 1e-9


def build_competitor(M, B, subset):
    """M のエッジ部分集合 subset を縮約した競合解 (M', B') を作る。

    W = (I - M_sub)^{-1} による座標変換 h' = W^{-1} h。対角を 1 に正規化して
    M' の対角が 0(自己ループなし)になるようにする。
    """
    h_dim = M.shape[0]
    I = np.eye(h_dim)
    M_sub = np.zeros_like(M)
    for (i, j) in subset:
        M_sub[i, j] = M[i, j]
    W = np.linalg.inv(I - M_sub)

    IM = (I - M) @ W
    d = np.diag(IM)
    if np.any(np.abs(d) < 1e-8):
        return None                      # 正規化不能(対角が 0)
    D = np.diag(1.0 / d)
    M_new = I - D @ IM
    B_new = D @ B @ W
    np.fill_diagonal(M_new, 0.0)         # 数値誤差の掃除(構成上ゼロ)
    return M_new, B_new


def is_cyclic(M, tol=TOL):
    """M の有向グラフ(i <- j)が巡回を含むか。notears 罰則が効くかの判定。"""
    A = (np.abs(M) > tol).astype(float)
    reach = A.copy()
    for _ in range(len(M)):
        reach = ((reach @ A) > 0).astype(float)
        if np.any(np.diag(reach) > 0):
            return True
    return False


def l0(M, B):
    S = np.vstack([np.eye(len(M)) - M, B])
    return int((np.abs(S) > TOL).sum())


def l1(M, B):
    """実装の罰則に対応する量。M_sparsity / B_sparsity は同係数(1e-3)なので単純和。"""
    return float(np.abs(M).sum() + np.abs(B).sum())


def verify_equivalence(M, B, subset, n=20000, seed=0):
    """競合解が本当に同じ観測分布を生むかを数値で確かめる。

    h' = W^{-1} h と置いたとき (I - M') h'_t - B' h'_{t-1} が D eps に一致し、
    かつ D eps の成分が独立(= GCL / KL 項では競合を排除できない)ことを見る。
    返り値は (残差の最大誤差, eps' の非対角相関の最大値)。
    """
    h_dim = M.shape[0]
    I = np.eye(h_dim)
    M_sub = np.zeros_like(M)
    for (i, j) in subset:
        M_sub[i, j] = M[i, j]
    W = np.linalg.inv(I - M_sub)
    Mc, Bc = build_competitor(M, B, subset)
    D = np.diag(1.0 / np.diag((I - M) @ W))

    rng = np.random.default_rng(seed)
    eps_prev = rng.laplace(size=(n, h_dim))
    eps = rng.laplace(size=(n, h_dim))
    h_prev = np.linalg.solve(I - M, eps_prev.T).T
    h = np.linalg.solve(I - M, (B @ h_prev.T + eps.T)).T

    Winv = I - M_sub
    hp, hp_prev = h @ Winv.T, h_prev @ Winv.T
    resid = hp @ (I - Mc).T - hp_prev @ Bc.T
    err = float(np.abs(resid - eps @ D.T).max())
    c = np.corrcoef((eps @ D.T).T)
    off = float(np.abs(c - np.diag(np.diag(c))).max())
    return err, off


def analyse(variant, h_dim=3):
    B, M = make_true_matrices(variant, h_dim=h_dim)

    print(f"\n{'=' * 78}")
    print(f"真値 variant = {variant}   (h_dim={h_dim})")
    print(f"{'=' * 78}")
    a8 = check_a8_structural_minimality(M, [B], verbose=False)
    print(f"A8 チェック: {'成立' if a8['a8_ok'] else '違反'}  "
          f"||S||_0 = {a8['true_count']}  競合 {a8['num_checked']} 件")
    print(f"真値: L0 = {l0(M, B)}  L1 = {l1(M, B):.4f}  巡回 = {is_cyclic(M)}")

    edges = [(i, j) for i in range(h_dim) for j in range(h_dim) if abs(M[i, j]) > TOL]
    rows = []
    for r in range(1, len(edges) + 1):
        for subset in itertools.combinations(edges, r):
            comp = build_competitor(M, B, subset)
            if comp is None:
                continue
            Mc, Bc = comp
            rows.append({
                "edges": subset, "l0": l0(Mc, Bc), "l1": l1(Mc, Bc),
                "cyclic": is_cyclic(Mc),
            })

    base_l0, base_l1 = l0(M, B), l1(M, B)
    print(f"\n{'縮約したエッジ':<22s} {'L0':>4s} {'vs真値':>7s} {'L1':>8s} {'vs真値':>9s} {'巡回':>5s}  判定")
    n_l0_tie, n_l1_win, n_survive = 0, 0, 0
    survivors = []
    for row in sorted(rows, key=lambda r: (r["l0"], r["l1"])):
        dl0 = row["l0"] - base_l0
        dl1 = row["l1"] - base_l1
        # 真値より悪くない = 目的関数がこの競合を排除できない
        blocked = []
        if dl0 > 0:
            blocked.append("L0")
        if dl1 > 1e-6:
            blocked.append("L1")
        if row["cyclic"]:
            blocked.append("巡回")
        if dl0 <= 0:
            n_l0_tie += 1
        if dl1 > 1e-6:
            n_l1_win += 1
        verdict = "排除: " + "/".join(blocked) if blocked else "★ 排除できない"
        if not blocked:
            n_survive += 1
            err, off = verify_equivalence(M, B, row["edges"])
            survivors.append((row["edges"], dl1, err, off))
        es = ",".join(f"{i}<-{j}" for i, j in row["edges"])
        print(f"{es:<22s} {row['l0']:>4d} {dl0:>+7d} {row['l1']:>8.4f} {dl1:>+9.4f} "
              f"{str(row['cyclic']):>5s}  {verdict}")

    print(f"\n  L0 で真値以下の競合: {n_l0_tie}/{len(rows)}  (0 なら A8 成立)")
    print(f"  L1 が真値より大きい競合: {n_l1_win}/{len(rows)}  "
          f"(全部なら実装の罰則も真値を選ぶ)")
    print(f"  どの項でも排除できない競合: {n_survive}/{len(rows)}")
    for es, dl1, err, off in survivors:
        e = ",".join(f"{i}<-{j}" for i, j in es)
        print(f"    [{e}] L1 差 = {dl1:+.3e}(厳密な同値なら 0)、"
              f"観測分布の再現誤差 {err:.2e}、eps' の非対角相関 最大 {off:.4f}")
    return {"variant": f"{variant} (m={h_dim})", "a8_ok": a8["a8_ok"], "n": len(rows),
            "l0_tie": n_l0_tie, "l1_win": n_l1_win, "survive": n_survive,
            "survivors": [{"edges": ",".join(f"{i}<-{j}" for i, j in es),
                           "l1_diff": dl1, "recon_err": err, "eps_offdiag": off}
                          for es, dl1, err, off in survivors]}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="A8 の競合解を全列挙して目的関数の値を比べる")
    ap.add_argument("--out", default=None,
                    help="まとめ表の書き出し先(.md。論文の A8 表をここから作る)")
    args = ap.parse_args()

    out = [analyse("paper"), analyse("a8_fixed"),
           analyse("a8_fixed", h_dim=5), analyse("a8_fixed", h_dim=8)]
    print(f"\n{'=' * 78}\nまとめ\n{'=' * 78}")
    print(f"{'variant':12s} {'A8':>6s} {'競合数':>6s} {'L0で同数以下':>12s} "
          f"{'L1で排除':>9s} {'排除不能':>9s}")
    for o in out:
        print(f"{o['variant']:12s} {'成立' if o['a8_ok'] else '違反':>6s} {o['n']:>6d} "
              f"{o['l0_tie']:>12d} {o['l1_win']:>9d} {o['survive']:>9d}")

    if args.out:
        lines = ["# A8 の競合解の全列挙(部分縮約クラス)", "",
                 "`test_a8_competitor.py --out` が生成。競合は W = (I − M_sub)⁻¹ による部分縮約で、",
                 "eps' = D·eps は成分ごとのスケール変更なので **GCL 項と KL 項では排除できない**",
                 "(効くのはスパース性と非巡回性だけ)。", "",
                 "| 真値 | A8 | 競合数 | L0 で真値以下 | L1 で排除 | どの項でも排除不能 |",
                 "|---|---|---|---|---|---|"]
        for o in out:
            lines.append(f"| {o['variant']} | {'成立' if o['a8_ok'] else '**違反**'} | {o['n']} | "
                         f"{o['l0_tie']} | {o['l1_win']} | {o['survive']} |")
        detail = [(o, s) for o in out for s in o["survivors"]]
        if detail:
            lines += ["", "## 排除できない競合の詳細", ""]
            for o, s in detail:
                lines.append(
                    f"- **{o['variant']}** 縮約エッジ `{s['edges']}`: L1 差 {s['l1_diff']:+.3e}、"
                    f"観測分布の再現誤差 {s['recon_err']:.2e}、eps′ の非対角相関 最大 {s['eps_offdiag']:.4f}"
                    " — 観測分布もノイズの独立性も保つので、目的関数のどの項でも真値と区別できない")
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
