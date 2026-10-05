"""Compare the instantaneous matrix M between two trained runs.

M is identified only up to signed permutation and a diagonal gauge, so two runs are
compared after aligning their latent coordinates: match h by correlation on a common set of
held-out tokens (Hungarian), carry the permutation and signs over to M, then undo the scale
gauge with `metrics.fix_gauge`. The matching quality is reported alongside -- if the
coordinates do not correspond, the M comparison means nothing.

Used for seed-to-seed reproducibility: a condition whose M does not agree across seeds
cannot be read, whatever else it scores (2026-09-28: component correlation 0.06 at 40k steps
under the degenerate solution).
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "synthetic"))
from gcl_sae.metrics import fix_gauge  # noqa: E402


def align_to(h_ref, h_other, M_other, B_other):
    """Match coordinates of another run to the reference, then undo the scale gauge."""
    m = h_ref.shape[1]
    corr = np.corrcoef(h_ref.T, h_other.T)[:m, m:]
    row, col = linear_sum_assignment(-np.abs(corr))
    signs = np.sign(corr[row, col])
    signs[signs == 0] = 1.0

    h_aligned = h_other[:, col] * signs
    sign_outer = np.outer(signs, signs)
    M_aligned = M_other[np.ix_(col, col)] * sign_outer
    B_aligned = [B[np.ix_(col, col)] * sign_outer for B in B_other]

    gauge = fix_gauge(B_aligned[0], M_aligned, h_ref.T, h_aligned.T)
    return {
        "M": gauge["M_regauged"],
        "match_abs_corr": [float(x) for x in np.abs(corr[row, col])],
        "mean_abs_corr": float(np.abs(corr[row, col]).mean()),
        "gauge_ratio": gauge["gauge_ratio"],
    }


def compare(a, b, names=("a", "b")):
    """a, b: dicts with 'h' (n, m) on common rows, 'M' (m, m) and 'B' (list of (m, m))."""
    aligned = align_to(a["h"], b["h"], b["M"], b["B"])
    diff = np.abs(a["M"] - aligned["M"])
    off = ~np.eye(len(diff), dtype=bool)
    scale = max(np.abs(a["M"])[off].max(), np.abs(aligned["M"])[off].max())
    return {
        "pair": list(names),
        "mean_abs_corr": aligned["mean_abs_corr"],
        "gauge_ratio": aligned["gauge_ratio"],
        "max_abs_diff": float(diff[off].max()),
        "mean_abs_diff": float(diff[off].mean()),
        "relative_max_diff": float(diff[off].max() / scale) if scale > 0 else None,
        "corr_of_entries": float(np.corrcoef(a["M"][off], aligned["M"][off])[0, 1]),
    }


def seed_agreement(runs):
    """All seed pairs of one condition. runs: {seed: {'h', 'M', 'B'}}."""
    pairs = [compare(runs[a], runs[b], (a, b)) for a, b in combinations(sorted(runs), 2)]
    if not pairs:
        return None
    return {
        "pairs": pairs,
        "median_corr_of_entries": float(np.median([p["corr_of_entries"] for p in pairs])),
        "median_h_match": float(np.median([p["mean_abs_corr"] for p in pairs])),
    }
