"""Check the condition A4 is actually standing in for, on real activations.

Reading the proof (docs/papers/非線形モデルにおける同定可能性.md, Lemma 1) shows A4 is
used in exactly two places, both inside the time-t conditional slice: Step 1 reduces the
time-series setting to a static one by fixing the history, and Step 2 needs the map
G: eps -> eps_hat to be free of u. Neither invokes the t' > t half of A4.

What Step 3 does need is that the differencing over m+1 values of u can be carried out
*at a fixed conditioning set*. The estimated model conditions on the L-lag window only
(gcl_sae/model.py estimate_prior reads h[:, 0] and h[:, 1]), so the conditioning set is
the window w = (h_{t-1}, h_t), not the whole history. The requirement therefore becomes:
u must still vary over at least m+1 values on a common region of window space.

In theory this holds for free -- Laplace innovations have full support, so
p(w | u) > 0 everywhere for every u. In finite samples it can still fail: if the domains
occupy disjoint regions of window space, no neighbourhood contains m+1 domains and the
difference has nothing to difference. That is what this script measures.

Two numbers per candidate, on the PCA-m window coordinates:
  - neighbourhood diversity: distinct u values among the K nearest neighbours, and the
    fraction of query points whose neighbourhood reaches m+1 distinct values.
  - predictability: held-out accuracy of multinomial logistic regression w -> u, against
    the majority-class rate. Accuracy near 1 means u is pinned down by the window.

Both are reported with and without the per-domain centering that was adopted on
2026-09-28, since centering removes exactly the location offsets that separate domains.

LIMITATION (2026-09-29) -- this script can reject a u but cannot certify one.
  1. The probe is too weak. syntax is a deterministic function of x_t, yet the linear
     probe on the PCA-5 window recovers it 65% of the time; on the full 768-dim x_t it is
     95.5%. So "not predictable here" does not mean "not predictable".
  2. It probes the wrong space. The estimator conditions on the *model's own* h, and the
     encoder is free to write u into h when that helps the GCL term. For src_x_pos the
     top-5 principal directions give 0.327 but the trained model's h_{t-1} gives 0.733
     (majority 0.325); its matched control gives 0.229.
  The A4 check that can actually fail is `screening.u_probe` on the trained model's
  h_{t-1}, reported by screen_gcl.py and tracked over training by screen_lag.py.

Usage:
    ../.venv/bin/python check_a4.py --run ../results/realdata/<run>
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression

from extract_activations import load_run
from screen_gcl import build_pairs
from screening import build_u_candidates, fit_pca, project, save_json, token_tables


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--m", type=int, default=5, help="latent dimension; A3 needs m+1 domains")
    p.add_argument("--min-pos", type=int, default=2)
    p.add_argument("--keep-whitespace", action="store_true")
    p.add_argument("--n-neighbors", type=int, default=64)
    p.add_argument("--n-query", type=int, default=20_000)
    p.add_argument("--n-fit", type=int, default=120_000, help="rows used for the classifier")
    p.add_argument("--candidates",
                   default="sentpos,linepos,sentpos_x_linepos,src_x_pos,random")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def window_coords(x, rows, labels, domain_means):
    """Window (x_{t-1}, x_t) in PCA space, optionally centered per domain, standardized."""
    w = np.concatenate([x[rows - 1], x[rows]], axis=1)
    if domain_means is not None:
        w = w - np.tile(domain_means[labels], 2)
    std = w.std(axis=0)
    std[std == 0] = 1.0
    return w / std


def neighbourhood_diversity(w, labels, n_query, k, m, rng):
    """Distinct u values among the k nearest neighbours of random query points."""
    tree = cKDTree(w)
    query = rng.choice(len(w), size=min(n_query, len(w)), replace=False)
    _, idx = tree.query(w[query], k=k, workers=-1)
    neighbour_labels = labels[idx]
    distinct = np.array([len(np.unique(row)) for row in neighbour_labels])
    return {
        "mean_distinct": float(distinct.mean()),
        "median_distinct": float(np.median(distinct)),
        "min_distinct": int(distinct.min()),
        "frac_at_least_m_plus_1": float((distinct >= m + 1).mean()),
    }


def predictability(w, labels, rng, n_fit):
    """Held-out accuracy of a linear classifier w -> u, against the majority rate."""
    perm = rng.permutation(len(w))[:n_fit]
    split = int(0.8 * len(perm))
    train, test = perm[:split], perm[split:]
    clf = LogisticRegression(max_iter=1000, n_jobs=-1)
    clf.fit(w[train], labels[train])
    counts = np.bincount(labels[test], minlength=int(labels.max()) + 1)
    return {
        "accuracy": float(clf.score(w[test], labels[test])),
        "majority_rate": float(counts.max() / counts.sum()),
    }


def main():
    args = parse_args()
    run_dir = Path(args.run)
    acts, meta, _, config = load_run(run_dir)
    rows = build_pairs(meta, config, args.min_pos, args.keep_whitespace, config["model"])
    print(f"[rows] {len(rows)} usable window targets of {acts.shape[0]} tokens")

    mean, components, _, explained = fit_pca(acts, rows, args.m)
    x = project(acts, mean, components)
    print(f"[pca] m={args.m}, explained variance {explained:.3f}")

    rng = np.random.default_rng(args.seed)
    candidates = build_u_candidates(meta, rows, config["sources"], rng,
                                    token_tables(config["model"]))
    results = {"run": str(run_dir), "m": args.m, "n_rows": int(len(rows)),
               "explained_variance": explained, "n_neighbors": args.n_neighbors,
               "candidates": {}}

    for name in [c.strip() for c in args.candidates.split(",")]:
        labels = candidates[name]["labels"]
        n_domains = int(labels.max()) + 1
        entry = {"n_domains": n_domains, "meets_sv_domain_count": n_domains >= args.m + 1}
        for variant in ["raw", "centered"]:
            domain_means = None
            if variant == "centered":
                domain_means = np.zeros((n_domains, args.m))
                for k in range(n_domains):
                    sel = labels == k
                    if sel.any():
                        domain_means[k] = x[rows[sel]].mean(axis=0)
            w = window_coords(x, rows, labels, domain_means)
            entry[variant] = {
                **neighbourhood_diversity(w, labels, args.n_query, args.n_neighbors,
                                          args.m, np.random.default_rng(args.seed)),
                **predictability(w, labels, np.random.default_rng(args.seed + 1), args.n_fit),
            }
            d = entry[variant]
            print(f"[{name}/{variant}] {n_domains} domains | "
                  f"distinct in {args.n_neighbors}-NN: median {d['median_distinct']:.0f}, "
                  f"min {d['min_distinct']}, >=m+1 in {d['frac_at_least_m_plus_1']:.3f} | "
                  f"accuracy {d['accuracy']:.3f} vs majority {d['majority_rate']:.3f}")
        results["candidates"][name] = entry

    out = run_dir / "screening" / f"check_a4_m{args.m}.json"
    save_json(out, results)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
