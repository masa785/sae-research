"""Shape of the within-document autocorrelation, to decide the lag count L.

The structural equation carries L lags, (I-M)h_t = sum_tau B_tau h_{t-tau} + eps_t, and
everything so far has been L = 1 (gcl_sae/model.py estimate_prior reads two rows). The u
screening left 0.14 of autocorrelation at lag 20, which raised the question of whether one
lag is enough -- but 0.14 at a distant lag has two very different explanations:

  - a slowly decaying component: genuine lagged dynamics, fixed by raising L.
  - a flat floor that never decays: a constant offset per document or per domain. Adding
    lags would spend m^2 parameters per lag modelling a constant, which is the wrong fix.

This script separates them. It measures the within-document autocorrelation out to a lag
where a decaying component would have died, for four versions of the series:

  raw             projected activations, globally centered
  doc_centered    each document's own mean removed
  domain_centered each u domain's mean removed (the centering adopted on 2026-09-28)
  var1_resid      residual of the pooled within-document VAR(1) -- what L = 1 leaves behind

plus a control that shuffles token order inside each document, which sets the finite-sample
floor the measured values have to beat.

Usage:
    ../.venv/bin/python check_lag.py --run ../results/realdata/<run>
"""

import argparse
from pathlib import Path

import numpy as np

from extract_activations import load_run
from screen_gcl import build_pairs
from screening import COARSE_POS_EDGES, bin_positions, fit_pca, project, save_json

REPORT_LAGS = [1, 2, 4, 8, 16, 32, 64, 128]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--m", type=int, default=5)
    p.add_argument("--min-pos", type=int, default=2)
    p.add_argument("--keep-whitespace", action="store_true",
                   help="only affects the PCA basis; the autocorrelation always uses "
                        "consecutive tokens, since dropping tokens would break adjacency")
    p.add_argument("--max-lag", type=int, default=160)
    p.add_argument("--var-orders", default="1,2,4,8",
                   help="VAR orders whose residual autocorrelation to measure; these are "
                        "the linear surrogate for the choice of L")
    p.add_argument("--floor-from", type=int, default=96,
                   help="lags at or beyond this are averaged into the reported floor")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-figure", action="store_true")
    return p.parse_args()


def within_doc_acf(series, doc_id, valid, max_lag):
    """Autocorrelation per dimension, lags 1..max_lag, over pairs inside one document."""
    mean = series[valid].mean(axis=0)
    var = series[valid].var(axis=0)
    out = np.full((max_lag, series.shape[1]), np.nan)
    counts = np.zeros(max_lag, dtype=np.int64)
    for lag in range(1, max_lag + 1):
        pair = np.zeros(len(series), dtype=bool)
        pair[lag:] = valid[lag:] & valid[:-lag] & (doc_id[lag:] == doc_id[:-lag])
        rows = np.flatnonzero(pair)
        counts[lag - 1] = len(rows)
        if len(rows) < 1000:
            continue
        a = series[rows] - mean
        b = series[rows - lag] - mean
        out[lag - 1] = (a * b).mean(axis=0) / var
    return out, counts


def group_center(series, labels, valid):
    """Subtract each group's mean, computed over valid rows only."""
    out = series.copy()
    for k in np.unique(labels[valid]):
        sel = valid & (labels == k)
        out[sel] -= series[sel].mean(axis=0)
    return out


def var_residual(series, doc_id, valid, order):
    """Pooled within-document VAR(`order`) residual. Undefined rows are marked invalid."""
    target = valid.copy()
    for lag in range(1, order + 1):
        shifted = np.zeros(len(series), dtype=bool)
        shifted[lag:] = valid[:-lag] & (doc_id[lag:] == doc_id[:-lag])
        target &= shifted
    rows = np.flatnonzero(target)
    design = np.concatenate([series[rows - lag] for lag in range(1, order + 1)]
                            + [np.ones((len(rows), 1))], axis=1)
    coef, *_ = np.linalg.lstsq(design, series[rows], rcond=None)
    resid = np.zeros_like(series)
    resid[rows] = series[rows] - design @ coef
    r2 = 1.0 - resid[rows].var(axis=0) / series[rows].var(axis=0)
    return resid, target, r2


def shuffle_within_doc(series, doc_id, valid, rng):
    """Permute token order inside each document, keeping which rows are valid."""
    out = series.copy()
    order = np.argsort(doc_id, kind="stable")
    bounds = np.flatnonzero(np.diff(doc_id[order])) + 1
    for block in np.split(order, bounds):
        sel = block[valid[block]]
        out[sel] = series[rng.permutation(sel)]
    return out


def summarize(acf, floor_from, max_lag):
    mean = np.nanmean(acf, axis=1)
    at = {str(l): float(mean[l - 1]) for l in REPORT_LAGS if l <= max_lag}
    floor = float(np.nanmean(mean[floor_from - 1 :]))
    return {"mean_by_lag": mean.tolist(), "per_dim_by_lag": acf.tolist(),
            "at_lag": at, "floor": floor,
            "decaying_part_lag1": float(mean[0] - floor)}


def main():
    args = parse_args()
    run_dir = Path(args.run)
    acts, meta, _, config = load_run(run_dir)
    doc_id = meta["doc_id"].astype(np.int64)
    pos = meta["pos"]

    basis_rows = build_pairs(meta, config, args.min_pos, args.keep_whitespace, config["model"])
    mean, components, _, explained = fit_pca(acts, basis_rows, args.m)
    x = project(acts, mean, components)
    print(f"[pca] m={args.m}, explained variance {explained:.3f}")

    valid = pos >= args.min_pos
    source_id = meta["source_id"][:].astype(np.int64)
    coarse = bin_positions(pos, COARSE_POS_EDGES)
    _, domain = np.unique(source_id * (coarse.max() + 1) + coarse, return_inverse=True)
    print(f"[rows] {valid.sum()} tokens at position >= {args.min_pos}, "
          f"{len(np.unique(domain))} src_x_pos domains")

    doc_centered = group_center(x, doc_id, valid)
    rng = np.random.default_rng(args.seed)
    series = {
        "raw": (x, valid),
        "doc_centered": (doc_centered, valid),
        "domain_centered": (group_center(x, domain, valid), valid),
        "shuffled_control": (shuffle_within_doc(x, doc_id, valid, rng), valid),
    }

    # How many lags does it take to kill the residual autocorrelation? Fitted on the
    # document-centered series, so the constant offset is not counted as dynamics.
    var_r2 = {}
    for order in [int(o) for o in args.var_orders.split(",")]:
        resid, resid_valid, r2 = var_residual(doc_centered, doc_id, valid, order)
        series[f"var{order}_resid"] = (resid, resid_valid)
        var_r2[order] = r2.tolist()
        print(f"[var{order}] R^2 per dim {np.round(r2, 3).tolist()}")

    results = {"run": str(run_dir), "m": args.m, "min_pos": args.min_pos,
               "max_lag": args.max_lag, "floor_from": args.floor_from,
               "pca_explained_variance": explained, "var_r2_per_dim": var_r2,
               "series": {}}
    header = "  ".join(f"{l:>6}" for l in REPORT_LAGS if l <= args.max_lag)
    print(f"\n{'series':<17}{header}   {'floor':>6} {'decay':>6}")
    for name, (s, v) in series.items():
        acf, counts = within_doc_acf(s, doc_id, v, args.max_lag)
        summary = summarize(acf, args.floor_from, args.max_lag)
        summary["n_pairs_by_lag"] = counts.tolist()
        results["series"][name] = summary
        row = "  ".join(f"{summary['at_lag'][str(l)]:>6.3f}"
                        for l in REPORT_LAGS if l <= args.max_lag)
        print(f"{name:<17}{row}   {summary['floor']:>6.3f} "
              f"{summary['decaying_part_lag1']:>6.3f}")

    out = run_dir / "screening" / f"check_lag_m{args.m}.json"
    save_json(out, results)
    print(f"\n[saved] {out}")

    if not args.no_figure:
        make_figure(results, run_dir / "screening" / f"check_lag_m{args.m}.png")


def make_figure(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    lags = np.arange(1, results["max_lag"] + 1)
    styles = {"raw": "-", "doc_centered": "-", "domain_centered": "--",
              "shuffled_control": ":"}
    for ax, logx in zip(axes, [False, True]):
        for name, summary in results["series"].items():
            ax.plot(lags, summary["mean_by_lag"], styles.get(name, "-"),
                    label=name, lw=1.6)
        ax.axhline(0.0, color="k", lw=0.6)
        ax.set_xlabel("lag (tokens)")
        if logx:
            ax.set_xscale("log")
            ax.set_title("same, log lag axis")
        else:
            ax.set_ylabel("within-document autocorrelation (mean over dims)")
            ax.set_title(f"m={results['m']}, {results['run'].split('/')[-1]}")
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()
