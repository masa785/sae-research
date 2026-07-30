"""構造復元の離散指標(SHD)。

B_err / M_err は係数の L1 距離で「値まで合っているか」を測る連続指標だが、
因果探索の標準的な報告指標は構造(エッジ集合)の一致を測る SHD である。
Phase B の DoD が SHD を要求するため実装する。

M と B で数え方を分ける:
- **M(瞬間的因果、DAG)**: 順序対ではなく無向ペアごとに {なし, i→j, j→i} を比較し、
  不一致 1 件を距離 1 とする(標準 SHD。反転は 1 件として数え、削除+追加の 2 とは
  数えない)。M_mask="off_diag" のため自己ループは存在しない。
- **B(ラグ行列)**: エッジは必ず t-1 → t の向きを持つので反転という概念がない。
  よって成分ごとの有無の不一致数をそのまま距離とする(対角=自己持続も含む)。

閾値は真値の最小エントリ(w_inst=0.2)の半分程度を既定とする。
"""

import numpy as np


def _binarize(mat, threshold):
    return np.abs(np.asarray(mat, dtype=np.float64)) > threshold


def shd_instantaneous(M_est, M_true, threshold=0.1):
    """瞬間的因果行列 M の SHD(反転を 1 と数える)。"""
    E = _binarize(M_est, threshold)
    T = _binarize(M_true, threshold)
    h_dim = T.shape[0]
    missing = extra = reversed_ = 0
    for i in range(h_dim):
        for j in range(i + 1, h_dim):
            t = (T[i, j], T[j, i])
            e = (E[i, j], E[j, i])
            if t == e:
                continue
            if any(t) and any(e):
                reversed_ += 1        # 向きだけ違う(双方向推定もここに落ちる)
            elif any(t):
                missing += 1
            else:
                extra += 1
    return {"shd": missing + extra + reversed_, "missing": missing,
            "extra": extra, "reversed": reversed_}


def shd_lagged(B_est, B_true, threshold=0.1):
    """ラグ行列 B の SHD(成分ごとの有無の不一致数)。"""
    E = _binarize(B_est, threshold)
    T = _binarize(B_true, threshold)
    missing = int((T & ~E).sum())
    extra = int((E & ~T).sum())
    return {"shd": missing + extra, "missing": missing, "extra": extra}


def align_signs(B_est, M_est, B_true, M_true):
    """符号不定性を「同定の等価類の範囲で」解消する。

    同定可能性が言うのは ĥ = D P h(D は対角、符号を含む)までなので、置換を直したあとも
    符号の自由度が残る。ĥ_i = d_i h_i とすると推定方程式
    ĥ_t = M̂ ĥ_t + B̂ ĥ_{t-1} は真値座標で M[i,j] = (d_j/d_i)·M̂[i,j] となり、
    符号だけを見れば **s_i s_j 倍**(s = sign(d))。つまり許されるのは
    「i 番目を反転したら M の第 i 行と第 i 列がまとめて反転する」という**連動した変化**だけ。

    ところが従来の評価は `|推定値|` と真値を成分ごとに比較しており、この連動を無視して
    **どんな符号パターンでも通してしまう**(等価類より緩い)。本関数は符号ベクトル
    s ∈ {±1}^m を全探索し(m=3 で 8 通り、m=8 でも 256 通り)、diag(s)·M̂·diag(s) が
    真値に最も近い s を選んで**符号付きで**比較できるようにする。

    Returns:
        dict(signs, B_aligned, M_aligned, B_err, M_err, sum_err)
    """
    B_est = np.asarray(B_est, dtype=np.float64)
    M_est = np.asarray(M_est, dtype=np.float64)
    B_true = np.asarray(B_true, dtype=np.float64)
    M_true = np.asarray(M_true, dtype=np.float64)
    h_dim = M_true.shape[0]

    best = None
    for bits in range(2 ** h_dim):
        s = np.array([1.0 if (bits >> i) & 1 == 0 else -1.0 for i in range(h_dim)])
        S = np.outer(s, s)              # (i,j) -> s_i s_j
        B_c, M_c = B_est * S, M_est * S
        err = np.abs(B_c - B_true).sum() + np.abs(M_c - M_true).sum()
        if best is None or err < best[0]:
            best = (err, s, B_c, M_c)

    err, s, B_c, M_c = best
    return {
        "signs": [int(x) for x in s],
        "B_aligned": B_c, "M_aligned": M_c,
        "B_err": float(np.abs(B_c - B_true).sum()),
        "M_err": float(np.abs(M_c - M_true).sum()),
        "sum_err": float(err),
    }


def compute_shd(B_est, M_est, B_true, M_true, threshold=0.1):
    """B と M の SHD をまとめて返す(合計 shd_total つき)。"""
    b = shd_lagged(B_est, B_true, threshold)
    m = shd_instantaneous(M_est, M_true, threshold)
    return {
        "shd_B": b["shd"], "shd_B_missing": b["missing"], "shd_B_extra": b["extra"],
        "shd_M": m["shd"], "shd_M_missing": m["missing"], "shd_M_extra": m["extra"],
        "shd_M_reversed": m["reversed"],
        "shd_total": b["shd"] + m["shd"],
        "shd_threshold": float(threshold),
    }
