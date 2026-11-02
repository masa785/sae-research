"""Does the trained model's noise actually vary with u enough to identify each component?

Identification by GCL needs the scale of every noise component eps_i to change across the
domains of u, and the m components to change in different ways (A3: the matrix of
lambda_i(u_j) - lambda_i(u_0) has rank m). This script measures that on held-out tokens for
saved models from screen_lag.py, against a null where u is shuffled across tokens.

  - scales: per domain d and component i, b_{d,i} = mean |eps_i| (Laplace scale), using only
    domains with at least --min-count tokens.
  - singular values of the domain-centred log-scale matrix (domains x m). sigma_min above
    the 95% point of the shuffled-u null means all m directions vary with u beyond noise.
    The A3 form (screening.sv_condition, lambda = -1/b relative to the first domain) is
    reported as well.
  - per-component variability: weighted s.d. of log b_i over domains, against the null.
  - profile correlation: correlation between components of their log-scale profiles over
    domains. Two components whose profiles are proportional (|r| near 1) are told apart only
    up to mixing by GCL.
  - the model's own lambda(u) from the scorer (gcl_param_net), same singular values and
    profile correlations, as a cross-check that does not go through eps-hat.
  - everything again on the prose-only subset (documents not from code / LaTeX / math
    sources), to see whether u keeps enough variation there (a gate for retraining on prose).

Usage:
    ../.venv/bin/python check_identifiability.py --run ../results/realdata/<run> \
        --model <run>/models/nopunct_L1_none_s0.pt [...]
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from analyze_cooccur import load_model
from extract_activations import load_run
from screen_gcl import build_pairs, latents_and_eps, per_component_rms, resolve_device
from screen_lag import make_fetch
from screening import load_syntax, build_u_candidates, domain_scales, normalize_scales, save_json, sv_condition, token_tables

NON_PROSE = {"Github", "StackExchange", "ArXiv", "DM Mathematics"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--model", required=True, nargs="+")
    p.add_argument("--u", default="sent_x_line_x_prevsyn")
    p.add_argument("--min-count", type=int, default=200, help="domains with fewer tokens are dropped")
    p.add_argument("--n-null", type=int, default=200, help="shuffled-u replicates")
    p.add_argument("--n-boot", type=int, default=100, help="within-domain bootstrap replicates")
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return p.parse_args()


def log_scales(eps, labels, n_domains, min_count):
    scale, _, counts = domain_scales(eps, labels, n_domains)
    keep = counts >= min_count
    return np.log(scale[keep]), counts[keep], scale, counts


def centred_svals(logb, counts):
    w = counts / counts.sum()
    centred = (logb - w @ logb) * np.sqrt(w)[:, None]
    return np.linalg.svd(centred, compute_uv=False)


def component_sd(logb, counts):
    w = counts / counts.sum()
    return np.sqrt(w @ (logb - w @ logb) ** 2)


def profile_corr(logb, counts):
    w = counts / counts.sum()
    c = (logb - w @ logb) * np.sqrt(w)[:, None]
    cov = c.T @ c
    d = np.sqrt(np.diag(cov))
    return cov / np.outer(d, d)


def measure(eps, labels, n_domains, args, rng):
    logb, counts, scale, all_counts = log_scales(eps, labels, n_domains, args.min_count)
    out = {"n_tokens": int(len(eps)), "n_domains_used": int(len(counts))}
    if len(counts) <= eps.shape[1]:
        out["too_few_domains"] = True
        return out
    sv = centred_svals(logb, counts)
    sd = component_sd(logb, counts)
    null_sv, null_sd = [], []
    for _ in range(args.n_null):
        lb, c, _, _ = log_scales(eps, rng.permutation(labels), n_domains, args.min_count)
        null_sv.append(centred_svals(lb, c))
        null_sd.append(component_sd(lb, c))
    null_sv, null_sd = np.array(null_sv), np.array(null_sd)
    boot_min = []
    for _ in range(args.n_boot):
        idx = np.concatenate([rng.choice(np.flatnonzero(labels == k), size=(labels == k).sum())
                              for k in np.unique(labels)])
        lb, c, _, _ = log_scales(eps[idx], labels[idx], n_domains, args.min_count)
        boot_min.append(centred_svals(lb, c)[-1])
    out.update({
        "singular_values": sv.tolist(),
        "sigma_min": float(sv[-1]),
        "sigma_min_boot_ci": [float(np.percentile(boot_min, 2.5)), float(np.percentile(boot_min, 97.5))],
        "null_sigma_min_p95": float(np.percentile(null_sv[:, -1], 95)),
        "null_sigma_max_p95": float(np.percentile(null_sv[:, 0], 95)),
        "n_svals_above_null": int((sv > np.percentile(null_sv[:, 0], 95)).sum()),
        "component_sd": sd.tolist(),
        "component_sd_null_p95": np.percentile(null_sd, 95, axis=0).tolist(),
        "profile_corr": profile_corr(logb, counts).tolist(),
        "a3": sv_condition(normalize_scales(scale, all_counts), all_counts, args.min_count),
    })
    return out


def scorer_lambda(model, n_domains, device):
    with torch.no_grad():
        u = torch.arange(n_domains, device=device)
        params = model.gcl_param_net(model.u_embedding(u))
        return params[:, :model.h_dim].cpu().numpy()


def main():
    args = parse_args()
    device = resolve_device(args.device)
    acts, meta, docs, config = load_run(args.run)
    rng = np.random.default_rng(0)
    results = {}
    for model_path in args.model:
        model, ckpt = load_model(model_path, acts, device)
        st, n_lags = ckpt["settings"], ckpt["n_lags"]
        rows = build_pairs(meta, config, max(st["min_pos"], n_lags), st["keep_whitespace"],
                           config["model"], drop_punct=st.get("drop_punct", False),
                           exclude_sources=st.get("exclude_sources"))
        cands = build_u_candidates(meta, rows, config["sources"], np.random.default_rng(0),
                                   token_tables(config["model"]),
                                grammar=load_syntax(args.run))
        labels_all, n_domains = cands[args.u]["labels"], int(cands[args.u]["labels"].max()) + 1
        n_docs = len(docs)
        val_docs = np.zeros(n_docs, dtype=bool)
        val_docs[np.random.default_rng(0).permutation(n_docs)[
            : max(1, int(n_docs * st["val_doc_frac"]))]] = True
        is_val = val_docs[meta["doc_id"][rows]]
        train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
        norm = per_component_rms(acts, rows[train_idx])
        fetch = make_fetch(acts, rows, n_lags, norm, np.zeros((1, acts.shape[1]), dtype=np.float32),
                           np.zeros(len(rows), dtype=np.int64))
        _, _, eps = latents_and_eps(model, fetch, val_idx, device)
        labels = labels_all[val_idx]
        prose = np.array([docs[d]["source"] not in NON_PROSE for d in meta["doc_id"][rows[val_idx]]])

        lam = scorer_lambda(model, n_domains, device)
        counts = np.bincount(labels, minlength=n_domains)
        keep = counts >= args.min_count
        lam_c = (lam[keep] - (counts[keep] / counts[keep].sum()) @ lam[keep]) * np.sqrt(counts[keep] / counts[keep].sum())[:, None]
        lam_sv = np.linalg.svd(lam_c, compute_uv=False)
        lam_cov = lam_c.T @ lam_c
        lam_corr = lam_cov / np.outer(np.sqrt(np.diag(lam_cov)), np.sqrt(np.diag(lam_cov)))

        name = Path(model_path).stem
        results[name] = {
            "all": measure(eps, labels, n_domains, args, rng),
            "prose": measure(eps[prose], labels[prose], n_domains, args, rng),
            "scorer_lambda": {"singular_values": lam_sv.tolist(), "profile_corr": lam_corr.tolist()},
        }
        r = results[name]
        print(f"\n===== {name} =====")
        for part in ("all", "prose"):
            x = r[part]
            if x.get("too_few_domains"):
                print(f"  {part}: too few domains ({x['n_domains_used']})")
                continue
            print(f"  {part}: {x['n_tokens']} tokens, {x['n_domains_used']} domains | "
                  f"sigma {np.round(x['singular_values'], 4)} | sigma_min {x['sigma_min']:.4f} "
                  f"(boot {x['sigma_min_boot_ci'][0]:.4f}-{x['sigma_min_boot_ci'][1]:.4f}) "
                  f"vs null p95 {x['null_sigma_min_p95']:.4f} / null max p95 {x['null_sigma_max_p95']:.4f} "
                  f"| above null {x['n_svals_above_null']}/{len(x['singular_values'])}")
            print(f"    component sd {np.round(x['component_sd'], 3)} vs null p95 {np.round(x['component_sd_null_p95'], 3)}")
            pc = np.array(x["profile_corr"])
            off = pc[~np.eye(len(pc), dtype=bool)]
            print(f"    max |profile corr| {np.abs(off).max():.3f}  | A3 rank {x['a3']['rank']}/{len(pc)} sigma_min {x['a3']['sigma_min']:.4f}")
        lc = np.array(r["scorer_lambda"]["profile_corr"])
        print(f"  scorer lambda: sigma {np.round(lam_sv, 4)} | max |profile corr| "
              f"{np.abs(lc[~np.eye(len(lc), dtype=bool)]).max():.3f}")

    out = Path(args.run) / "screening" / f"identifiability{args.tag}.json"
    save_json(out, results)
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
