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
