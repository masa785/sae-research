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


def _conjugate(mat, scales):
    """diag(s)^-1 @ mat @ diag(s), i.e. ``mat[i, j] * s_j / s_i``."""
    s = np.asarray(scales, dtype=np.float64)
    return np.asarray(mat, dtype=np.float64) * (s[None, :] / s[:, None])


def fix_gauge(B_est, M_est, h_true, h_est):
    """Undo the diagonal gauge, mapping the estimated coefficients back to the true scale.

    Identifiability only pins the latents down to ĥ = D P h with D diagonal, so the
    estimated coefficients inherit that gauge. Writing ĥ_i = d_i h_i and substituting
    into ĥ_t = M̂ ĥ_t + B̂ ĥ_{t-1} gives

        M̂[i, j] = (d_i / d_j) · M[i, j]        (same for B)

    so comparing M̂ against M entrywise with a *fixed* threshold is **not invariant over
    the equivalence class**. With true entries at w_inst = 0.2 and a threshold of 0.1, a
    single coordinate pair whose scales differ by 2x flips a real edge to "missing". The
    number of such ratios is m(m-1) -- 6 at h_dim=3 but 56 at h_dim=8 -- so the chance
    that some pair drifts far enough grows with the dimension, while MCC, being
    correlation based and hence scale invariant, shows nothing.

    Since ``d`` is exactly the unidentifiable part, undoing it is a property of the
    evaluation, not of the model: ``D^-1 M̂ D`` recovers M up to the sign pattern
    s_i s_j that :func:`align_signs` already searches over. This mirrors what the
    postprocessing already does for the permutation, which is the other unidentifiable
    factor. The true matrices are left untouched, so the threshold keeps its original
    meaning relative to w_inst.

    Args:
        B_est, M_est: estimated coefficients, already permutation-aligned to the truth.
        h_true, h_est: latents shaped (h_dim, n_samples), permutation-aligned, i.e. row i
            of ``h_est`` is the estimate matched to row i of ``h_true``.

    Returns:
        dict with the regauged matrices and the gauge diagnostics. ``gauge_ratio``
        (max d / min d) is the quantity that decides whether this correction can matter
        at all: the threshold only mislabels an edge once a *pair* of scales differs by
        w_inst / shd_threshold (2x in the standard setting), so a ``gauge_ratio`` below
        that bound rules the mechanism out without any further work.
    """
    h_true = np.asarray(h_true, dtype=np.float64)
    h_est = np.asarray(h_est, dtype=np.float64)
    if h_true.shape != h_est.shape:
        raise ValueError(f"h_true {h_true.shape} and h_est {h_est.shape} must match")

    sigma = np.std(h_true, axis=1)
    sigma_hat = np.std(h_est, axis=1)
    if np.any(sigma <= 0) or np.any(sigma_hat <= 0):
        raise ValueError("a latent coordinate is constant; cannot fix the gauge")

    # d_i = scale of the estimate relative to the truth; only ratios d_i / d_j matter,
    # so any global factor cancels in the conjugation below.
    d = sigma_hat / sigma
    return {
        # M̂[i,j] = (d_i/d_j) M[i,j], so dividing it back out is mat[i,j] * d_j / d_i
        "B_regauged": _conjugate(B_est, d),
        "M_regauged": _conjugate(M_est, d),
        "sigma_true": [float(x) for x in sigma],
        "sigma_est": [float(x) for x in sigma_hat],
        "gauge_d": [float(x) for x in d],
        "gauge_ratio": float(d.max() / d.min()),
    }


def shd_instantaneous(M_est, M_true, threshold=0.1, true_threshold=None):
    """瞬間的因果行列 M の SHD(反転を 1 と数える)。

    `true_threshold` を渡すと真値側だけ別の閾値で二値化する。閾値スイープのように
    推定側の閾値を w_inst 以上まで振る場合、同じ閾値を真値にも当てると**真のエッジ自体が
    消えて**問題が勝手に易しくなるため、真値の台は固定しておく必要がある。
    """
    E = _binarize(M_est, threshold)
    T = _binarize(M_true, threshold if true_threshold is None else true_threshold)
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


def shd_lagged(B_est, B_true, threshold=0.1, true_threshold=None):
    """ラグ行列 B の SHD(成分ごとの有無の不一致数)。

    `true_threshold` の意味は :func:`shd_instantaneous` と同じ。
    """
    E = _binarize(B_est, threshold)
    T = _binarize(B_true, threshold if true_threshold is None else true_threshold)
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


def shd_threshold_sweep(B_est, M_est, B_true, M_true, thresholds):
    """SHD as a function of the threshold applied to the *estimate*.

    The default 0.1 is half of w_inst = 0.2, but nothing pins it down beyond that, and
    weight decay plus the L1 terms shrink M̂ towards the threshold from above. Reporting
    the curve separates "the structure is wrong" from "the cut is in the wrong place".

    The true support is held fixed (binarised at 0, i.e. exactly its nonzero pattern)
    while the estimate's threshold is swept. Sweeping both together would silently make
    the task easier past w_inst, where the true 0.2 entries drop out of the target graph.
    """
    out = []
    for t in thresholds:
        shd = compute_shd(B_est, M_est, B_true, M_true, threshold=float(t),
                          true_threshold=0.0)
        out.append({"threshold": float(t), "shd_total": shd["shd_total"],
                    "shd_B": shd["shd_B"], "shd_M": shd["shd_M"],
                    "shd_B_missing": shd["shd_B_missing"], "shd_B_extra": shd["shd_B_extra"],
                    "shd_M_missing": shd["shd_M_missing"], "shd_M_extra": shd["shd_M_extra"]})
    return out


def compute_shd(B_est, M_est, B_true, M_true, threshold=0.1, true_threshold=None):
    """B と M の SHD をまとめて返す(合計 shd_total つき)。

    `true_threshold` を渡すと真値側だけ別の閾値で二値化する(:func:`shd_instantaneous` 参照)。
    既定の None は従来どおり両側とも `threshold` で切るので、既存の呼び出しは不変。
    """
    b = shd_lagged(B_est, B_true, threshold, true_threshold)
    m = shd_instantaneous(M_est, M_true, threshold, true_threshold)
    return {
        "shd_B": b["shd"], "shd_B_missing": b["missing"], "shd_B_extra": b["extra"],
        "shd_M": m["shd"], "shd_M_missing": m["missing"], "shd_M_extra": m["extra"],
        "shd_M_reversed": m["reversed"],
        "shd_total": b["shd"] + m["shd"],
        "shd_threshold": float(threshold),
    }
