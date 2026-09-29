"""Screen u candidates on the SV condition (A3) and report noise diagnostics (A2/A7).

For each candidate u this reports, on PCA-projected VAR(1) residuals:
  - the SV-condition rank and smallest singular value of [lambda_i(u_j) - lambda_i(u_0)]
  - the same quantity for shuffled labels, which is the null: finite samples give a
    nonzero sigma_min even when u modulates nothing, so only the gap to this null counts
  - how much u moves the location of the residuals relative to their scale
    (the theory assumes mean-zero, scale-only modulation)
  - excess kurtosis per dimension (A7 asks for non-Gaussian noise)
  - the autocorrelation decay of the projected series (how many lags B should carry)

Usage:
    ../.venv/bin/python screen_sv.py --run ../results/realdata/<run> --m 5
"""

import argparse

import numpy as np
from scipy import stats

from extract_activations import load_run
from screening import (
    build_u_candidates,
    token_tables,
    domain_scales,
    fit_pca,
    fit_var1,
    normalize_scales,
    project,
    save_json,
    sv_condition,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="extraction run directory")
    p.add_argument("--m", type=int, default=5, help="number of principal directions (= h_dim)")
    p.add_argument("--min-pos", type=int, default=2,
                   help="ignore the first tokens of each document; position 0 is an outlier "
                        "and position 1 is predicted from it")
    p.add_argument("--min-domain-tokens", type=int, default=1000,
                   help="domains with fewer tokens are dropped from the SV check")
    p.add_argument("--drop-whitespace-tokens", action="store_true",
                   help="drop tokens whose text is whitespace only. The top principal direction "
                        "is dominated by newlines (massive activations), which are heavy tailed "
                        "and unevenly distributed across sources")
    p.add_argument("--n-null", type=int, default=20, help="number of label shuffles for the null")
    p.add_argument("--max-lag", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def autocorrelation(x, doc_id, pos, max_lag, min_pos):
    """Within-document autocorrelation of each projected dimension, lags 1..max_lag."""
    out = np.zeros((max_lag, x.shape[1]))
    centered = x - x[pos >= min_pos].mean(axis=0)
    var = centered[pos >= min_pos].var(axis=0)
    for lag in range(1, max_lag + 1):
        rows = np.flatnonzero((pos >= min_pos + lag) & (doc_id == np.roll(doc_id, lag)))
        if len(rows) == 0:
            continue
        out[lag - 1] = (centered[rows] * centered[rows - lag]).mean(axis=0) / var
    return out


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    acts, meta, _, config = load_run(args.run)
    pos, doc_id = meta["pos"], meta["doc_id"]

    keep_token = np.ones(len(pos), dtype=bool)
    if args.drop_whitespace_tokens:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config["model"])
        whitespace_ids = {i for tok, i in tokenizer.get_vocab().items()
                          if not tokenizer.convert_tokens_to_string([tok]).strip()}
        keep_token = ~np.isin(meta["token_id"], list(whitespace_ids))
        print(f"[filter] dropping {(~keep_token).sum()} whitespace tokens "
              f"({(~keep_token).mean():.3f} of the corpus)")

    # Fit the PCA basis on every token that can appear as a target or a predictor.
    fit_rows = np.flatnonzero((pos >= 1) & keep_token)
    mean, components, eigvals, explained = fit_pca(acts, fit_rows, args.m)
    projected = project(acts, mean, components)
    print(f"[pca] m={args.m} explains {explained:.3f} of the variance on {len(fit_rows)} tokens")

    target_rows = np.flatnonzero((pos >= args.min_pos) & keep_token)
    var_coef, var_intercept, resid, var_r2 = fit_var1(projected, target_rows)
    print(f"[var1] R^2 per dim: {np.round(var_r2, 3).tolist()}")

    candidates = build_u_candidates(meta, target_rows, config["sources"], rng,
                                    token_tables(config["model"]))
    results = {}
    for name, cand in candidates.items():
        labels = cand["labels"]
        n_domains = int(labels.max()) + 1
        scale, loc, counts = domain_scales(resid, labels, n_domains)
        scale_norm = normalize_scales(scale, counts)
        observed = sv_condition(scale_norm, counts, args.min_domain_tokens)

        null_sigma = []
        for _ in range(args.n_null):
            shuffled = rng.permutation(labels)
            s_null, _, c_null = domain_scales(resid, shuffled, n_domains)
            null = sv_condition(normalize_scales(s_null, c_null), c_null, args.min_domain_tokens)
            null_sigma.append(null["sigma_min"])
        null_sigma = np.array(null_sigma)

        used = counts >= args.min_domain_tokens
        spread = (scale_norm[used].max(axis=0) - scale_norm[used].min(axis=0)) / scale_norm[used].mean(axis=0)
        location_ratio = np.abs(loc[used] / scale[used]).max(axis=0)

        # The max alone cannot tell a real location shift from a small noisy domain
        # (2026-09-29). Per domain, compare the worst-dimension |loc|/scale with its
        # sampling noise: the mean of n Laplace draws has sd sqrt(2) b / sqrt(n).
        per_domain = np.abs(loc / scale).max(axis=1)
        noise = np.sqrt(2.0) / np.sqrt(np.maximum(counts, 1))
        shifted = (per_domain > 3 * noise) & (counts > 0)
        weights = counts / counts.sum()

        results[name] = {
            "n_domains": n_domains,
            "n_domains_used": observed["n_domains_used"],
            "domain_token_counts": counts.tolist(),
            "domain_names": cand["names"],
            "sv": observed,
            "null_sigma_min": {
                "mean": float(null_sigma.mean()),
                "max": float(null_sigma.max()),
                "ratio_observed_to_null_mean": float(observed["sigma_min"] / null_sigma.mean())
                if null_sigma.mean() > 0 else float("inf"),
            },
            "scale_spread_per_dim": spread.tolist(),
            "max_location_over_scale_per_dim": location_ratio.tolist(),
            "location_over_scale_per_domain": per_domain.tolist(),
            "location_weighted_mean": float((weights * per_domain).sum()),
            "location_shifted_domains": int(shifted.sum()),
            "location_shifted_token_fraction": float(weights[shifted].sum()),
        }
        print(f"[{name}] domains {observed['n_domains_used']}/{n_domains} used, "
              f"rank {observed['rank']}/{args.m}, sigma_min {observed['sigma_min']:.4f} "
              f"(null {null_sigma.mean():.4f}, ratio {results[name]['null_sigma_min']['ratio_observed_to_null_mean']:.2f}), "
              f"scale spread {spread.min():.3f}-{spread.max():.3f}, "
              f"|loc|/scale <= {location_ratio.max():.3f} "
              f"(weighted mean {results[name]['location_weighted_mean']:.3f}, "
              f"{int(shifted.sum())}/{n_domains} domains beyond 3x noise)")

    kurtosis = stats.kurtosis(resid, axis=0, fisher=True)
    acf = autocorrelation(projected, doc_id, pos, args.max_lag, args.min_pos)
    print(f"[kurtosis] per dim: {np.round(kurtosis, 2).tolist()} (0 = Gaussian, Laplace = 3)")
    print(f"[acf] mean over dims, lags 1,2,5,10,20: "
          f"{np.round(acf.mean(axis=1)[[0, 1, 4, 9, 19]], 3).tolist()}")

    suffix = "_nows" if args.drop_whitespace_tokens else ""
    save_json(f"{args.run}/screening/screen_sv_m{args.m}{suffix}.json", {
        "run": args.run,
        "m": args.m,
        "min_pos": args.min_pos,
        "drop_whitespace_tokens": args.drop_whitespace_tokens,
        "min_domain_tokens": args.min_domain_tokens,
        "n_null": args.n_null,
        "seed": args.seed,
        "n_tokens_used": int(len(target_rows)),
        "pca_explained_variance": explained,
        "pca_eigenvalue_head": eigvals[: args.m + 5].tolist(),
        "var1_r2_per_dim": var_r2.tolist(),
        "var1_coef": var_coef.tolist(),
        "var1_intercept": var_intercept.tolist(),
        "residual_kurtosis_per_dim": kurtosis.tolist(),
        "autocorrelation_by_lag": acf.tolist(),
        "candidates": results,
    })


if __name__ == "__main__":
    main()
