"""仮定A8(構造最小性)の真値検証.

理論改訂(2026-07-19、docs/papers/非線形モデルにおける同定可能性.md)で導入された
仮定A8は「真の因果行列のスタック S = [I-M; B_1; ...; B_L] について、一般化置換行列
でない任意の可逆 W が ||S W||_0 > ||S||_0 を満たす」ことを要求する。

A8 が破れる系統的な反例は縮約形(reduced form)への吸収である:
W = (I-M_sub)^{-1}(M のエッジ部分集合 M_sub による部分縮約)は瞬間的因果を
ラグ側 B に押し込み、サポート総数が真値と同数になり得る(付録の反例参照)。
このとき (M, B) の分解は原理的に非同定であり、実験の真値として不適格。

本モジュールは全ての可逆 W を検査するわけではなく(不可能)、既知の系統的
競合クラス(M のエッジ部分集合による部分縮約)を全列挙して反証可能性チェックを
行う。これに通れば A8 の成立が保証されるわけではないが、既知の失敗モードは排除できる。
"""

import itertools

import numpy as np


def _support_count(mat, tol=1e-9):
    return int((np.abs(mat) > tol).sum())


def check_a8_structural_minimality(M, B_list, tol=1e-9, verbose=True):
    """M のエッジ部分集合による部分縮約 W = (I - M_sub)^{-1} を全列挙し、
    スタック S = [I-M; B_1; ...; B_L] のサポート総数が真値より増えるか検証する。

    Returns dict:
        a8_ok      : 全ての非自明な部分縮約が総数を厳密に増やすなら True
        true_count : ||S||_0
        violations : 総数が増えなかった競合のリスト [{edges, count, M_hat_count, ...}]
    """
    M = np.asarray(M, dtype=np.float64)
    B_list = [np.asarray(B, dtype=np.float64) for B in B_list]
    h_dim = M.shape[0]
    I = np.eye(h_dim)

    S = np.vstack([I - M] + B_list)
    true_count = _support_count(S, tol)

    edges = [(i, j) for i in range(h_dim) for j in range(h_dim)
             if abs(M[i, j]) > tol]

    violations = []
    results = []
    # 空集合(W=I、真値そのもの)を除く全部分集合を列挙
    for r in range(1, len(edges) + 1):
        for subset in itertools.combinations(edges, r):
            M_sub = np.zeros_like(M)
            for (i, j) in subset:
                M_sub[i, j] = M[i, j]
            W = np.linalg.inv(I - M_sub)
            count = _support_count(S @ W, tol)
            row = {"edges": list(subset), "count": count}
            results.append(row)
            if count <= true_count:
                violations.append(row)

    a8_ok = len(violations) == 0
    if verbose:
        print(f"[A8 check] ||S||_0 = {true_count}, M edges = {len(edges)}, "
              f"部分縮約競合 {len(results)} 件を検査")
        if a8_ok:
            print("[A8 check] ✓ 全ての部分縮約がサポート総数を厳密に増加 → 既知の失敗モードなし")
        else:
            print(f"[A8 check] ✗ A8 違反: {len(violations)} 件の競合が総数 <= 真値")
            for v in violations:
                print(f"  edges={v['edges']} -> count={v['count']} (true={true_count})")
            print("  この真値では (M,B) の分解が原理的に非同定の可能性がある。"
                  "真値行列の再設計を検討すること。")
    return {"a8_ok": a8_ok, "true_count": true_count,
            "violations": violations, "num_checked": len(results)}
