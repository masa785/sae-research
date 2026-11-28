"""Decide the lag count L and the centering, by asking whether M moves.

Background. The structural equation carries L lags and everything so far has been L = 1.
`check_lag.py` showed that the autocorrelation left at distant lags is mostly a per-document
mean offset, not dynamics, and that VAR(1) on the document-centered series already leaves at
most 0.044. So the question is not "is one lag obviously too few" but "does the choice change
the matrix we are going to interpret".

M is what the co-occurrence comparison will be built on, and the worry is the reduced-form
tradeoff of 付記1: structure that belongs on the lag side gets absorbed into the instantaneous
side. That is a statement about M, so measure it on M.

Four conditions, crossing
    L           1 or 2
    centering   per u domain or per document (997 means)
each trained twice. **The two seeds are the control**: a difference between conditions only
counts if it is larger than the difference between seeds of one condition. Without that the
comparison has no scale.

M is identified only up to signed permutation and a diagonal gauge, so runs are compared
after aligning their latent coordinates: match h by correlation on a common set of held-out
tokens (Hungarian), carry the permutation and signs over to M, then undo the scale gauge with
`metrics.fix_gauge`. The matching quality is reported alongside -- if the coordinates do not
correspond, the M comparison means nothing.

The second criterion is the one the theory names: A2 wants eps_hat to be independent across
time, so the within-document autocorrelation of eps_hat is reported per run. A lag count that
is too small leaves structure there.

Note on per-document centering: each document is centered by its own mean, including held-out
ones. That is not leakage -- at deployment the whole document is in hand, so it is a
within-document normalization, not a statistic borrowed from training.

Usage:
    ../.venv/bin/python screen_lag.py --run ../results/realdata/<run>
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "synthetic"))
from gcl_sae.data import generate_orthonormal_U  # noqa: E402
from gcl_sae.model import OvercompleteTemporalCausalGCLSAE  # noqa: E402

from compare_m import compare as compare_runs, seed_agreement  # noqa: E402
from extract_activations import load_run  # noqa: E402
from screen_gcl import COEFFS, build_pairs, evaluate, notears_penalty  # noqa: E402
from screen_gcl import latents_and_eps, per_component_rms, resolve_device  # noqa: E402
from screening import load_syntax, acf_split, build_u_candidates, save_json  # noqa: E402
from screening import series_autocorrelation, time_shuffled_control  # noqa: E402
from screening import center_within, token_tables, u_probe  # noqa: E402

ACF_LAGS = [1, 2, 4, 8]


class MultiLagGCLSAE(OvercompleteTemporalCausalGCLSAE):
    """(I - M) h_t = sum_{tau=1..L} B_tau h_{t-tau} + eps_t.

    The parent's single B is B_1; the rest are created only when L > 1, so the L = 1 path
    stays identical to the parent, random draws included.
    """

    def __init__(self, *args, n_lags=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_lags = n_lags
        self.B_extra = nn.ParameterList(
            [nn.Parameter(torch.randn(self.h_dim, self.h_dim) * 0.1)
             for _ in range(n_lags - 1)]
        )

    def lag_matrices(self):
        return [self.B] + list(self.B_extra)

    def estimate_prior(self, h):
        """h is (batch, n_lags + 1, h_dim); the last row is the target token."""
        I_M = torch.eye(self.h_dim, device=self.M.device) - self.get_M()
        eps = torch.matmul(h[:, -1, :], I_M.T)
        for tau, B in enumerate(self.lag_matrices(), start=1):
            eps = eps - torch.matmul(h[:, -1 - tau, :], B.T)
        return eps


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--h-dim", type=int, default=5)
    p.add_argument("--z-dim", type=int, default=20)
    p.add_argument("--topk", type=int, default=0,
                   help="active z units kept by TopK; 0 means h_dim (the old setting). "
                        "topk = h_dim leaves no slack in h = U^T z and breaks structure recovery "
                        "from h_dim = 6 on (synthetic, 2026-10-06); use 2 * h_dim")
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-3)
    p.add_argument("--wd", type=float, default=6e-4)
    p.add_argument("--min-pos", type=int, default=2)
    p.add_argument("--val-doc-frac", type=float, default=0.2)
    p.add_argument("--keep-whitespace", action="store_true")
    p.add_argument("--drop-punct", action="store_true",
                   help="also drop punctuation-only targets (screen_gcl.PUNCT_CHARS)")
    p.add_argument("--exclude-sources", default="",
                   help="comma-separated sources whose documents are dropped, e.g. "
                        "'Github,StackExchange,ArXiv,DM Mathematics' for prose only (2026-10-14)")
    p.add_argument("--lags", default="1,2")
    p.add_argument("--u", default="sentpos_x_linepos")
    p.add_argument("--save-models", action="store_true",
                   help="save each trained model's state_dict to <run>/models/, so the runs that "
                        "decide L can be reused as the main models")
    p.add_argument("--centerings", default="domain,document")
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--probe-every", type=int, default=2500)
    p.add_argument("--n-eval", type=int, default=40_000,
                   help="held-out target rows used for coordinate matching and eps ACF")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--tag", default="")
    return p.parse_args()


def group_means(acts, rows, labels, n_groups, norm_factor, chunk=50_000):
    """Mean activation per group, over the given rows."""
    total = np.zeros((n_groups, acts.shape[1]))
    count = np.zeros(n_groups)
    for start in range(0, len(rows), chunk):
        sl = slice(start, start + chunk)
        block = np.asarray(acts[rows[sl]], dtype=np.float64) / norm_factor
        np.add.at(total, labels[sl], block)
        np.add.at(count, labels[sl], 1)
    count[count == 0] = 1.0
    return (total / count[:, None]).astype(np.float32)


def make_fetch(acts, rows, n_lags, norm_factor, centers, center_ids):
    """Windows (x_{t-L}, ..., x_t) for target rows, normalized and centered."""

    def fetch(idx):
        target = rows[idx]
        window = np.stack(
            [np.asarray(acts[target - lag], dtype=np.float32)
             for lag in range(n_lags, -1, -1)],
            axis=1,
        )
        window /= norm_factor
        window -= centers[center_ids[idx]][:, None, :]
        return window

    return fetch


def train_one(tag, fetch, labels, train_idx, val_idx, n_lags, seed, args, device,
              probe=None):
    n_domains = int(labels.max()) + 1
    torch.manual_seed(seed)
    np.random.seed(seed)

    U = generate_orthonormal_U(args.z_dim, args.h_dim)
    model = MultiLagGCLSAE(
        x_dim=args.x_dim, h_dim=args.h_dim, z_dim=args.z_dim, U=U,
        num_domains=n_domains, hidden_dim=args.hidden_dim, topk=args.topk or args.h_dim,
        M_mask="off_diag", M_scale=2.0, gcl_score_form="k1", gcl_neg_resample=True,
        n_lags=n_lags,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    rng = np.random.default_rng(seed)
    eval_rng = np.random.default_rng(seed + 1)
    start = time.time()
    history, snapshots = [], []
    for step in range(args.steps):
        idx = train_idx[rng.choice(len(train_idx), size=args.batch_size, replace=False)]
        x = torch.as_tensor(fetch(idx), dtype=torch.float32, device=device)
        u = torch.as_tensor(labels[idx], dtype=torch.long, device=device)

        optimizer.zero_grad()
        out = model(x, u)
        M_current = model.get_M()
        loss = (
            F.mse_loss(out["x_hat"], x)
            + COEFFS["kl_div"] * torch.abs(out["eps_hat"]).mean()
            + COEFFS["M_sparsity"] * torch.abs(M_current).sum()
            + COEFFS["B_sparsity"] * sum(torch.abs(B).sum() for B in model.lag_matrices())
            + COEFFS["z_sparsity"] * torch.abs(out["z_hat"]).mean()
            + COEFFS["gcl"] * out["gcl_loss"]
            + COEFFS["notears"] * notears_penalty(M_current)
        )
        loss.backward()
        optimizer.step()

        # Snapshots along the way, so "has it stopped moving?" is answerable afterwards
        # without a second run.
        if probe is not None and (step % args.probe_every == 0 or step == args.steps - 1):
            gcl, recon = evaluate(model, fetch, labels, val_idx, args.batch_size,
                                  device, 5, np.random.default_rng(seed + 1))
            diag = probe(model)
            arrays = {k: diag.pop(k) for k in ("_h", "_M", "_B")}
            snap = {"step": step, "val_gcl": gcl, "val_recon": recon, **diag}
            history.append(snap)
            snapshots.append({"step": step, "h": arrays["_h"], "M": arrays["_M"],
                              "B": arrays["_B"]})
            split, hp = snap["eps_acf_split"], snap["h_probe_prev"]
            print(f"  [{tag}] step {step:6d} gcl {gcl:.4f} recon {recon:.4f} "
                  f"acf within {split['within']:.3f} offset {split['offset_floor']:.3f} "
                  f"(within by lag {', '.join(f'{v:.3f}' for v in snap['eps_acf_within'].values())}) "
                  f"u<-h_prev {hp['accuracy']:.3f}/{hp['majority']:.3f} "
                  f"max|M| {snap['M_max_abs']:.3f} ({time.time() - start:.0f}s)")

    val_gcl, val_recon = evaluate(model, fetch, labels, val_idx, args.batch_size,
                                  device, 5, eval_rng)
    print(f"  [{tag}] val_gcl {val_gcl:.4f} recon {val_recon:.4f} "
          f"({time.time() - start:.0f}s)")
    return model, {"val_gcl": val_gcl, "val_recon": val_recon, "history": history}, snapshots


def make_probe(fetch, labels, probe_idx, eval_idx, eval_doc, eval_pos, device):
    """Diagnostics on held-out rows, tracked along training (2026-09-29).

    The u screening was judged at 3000 steps, but at 40k steps the degenerate solution
    kept strengthening. So the two signatures of the encoder manufacturing a u effect are
    followed here over the whole run, next to M:
      - eps ACF split into within-document and per-document-offset parts (A2)
      - u read off the model's own h_{t-1} (A4)
    """

    def probe(model):
        te_prev, te_cur, eps = latents_and_eps(model, fetch, eval_idx, device)
        tr_prev, _, _ = latents_and_eps(model, fetch, probe_idx, device)
        off = ~np.eye(model.h_dim, dtype=bool)
        M = model.get_M().detach().cpu().numpy()
        return {
            "eps_acf": series_autocorrelation(eps, eval_doc, eval_pos, ACF_LAGS),
            "eps_acf_split": acf_split(eps, eval_doc, eval_pos, np.random.default_rng(9)),
            # Within-document ACF at every lag: what L has to absorb. With the offset part
            # removed, structure left at lag >= 2 is dynamics an L = 1 model leaves in eps.
            "eps_acf_within": series_autocorrelation(center_within(eps, eval_doc), eval_doc,
                                                     eval_pos, ACF_LAGS),
            "h_acf": series_autocorrelation(te_cur, eval_doc, eval_pos, ACF_LAGS),
            "h_probe_prev": u_probe(tr_prev, labels[probe_idx], te_prev, labels[eval_idx]),
            "M_max_abs": float(np.abs(M)[off].max()),
            # private: kept out of the JSON, used for M agreement across seeds per step
            "_h": te_cur,
            "_M": M.astype(np.float64),
            "_B": [B.detach().cpu().numpy().astype(np.float64) for B in model.lag_matrices()],
        }

    return probe


def main():
    args = parse_args()
    device = resolve_device(args.device)
    lags = [int(v) for v in args.lags.split(",")]
    centerings = [c.strip() for c in args.centerings.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    acts, meta, docs, config = load_run(args.run)
    args.x_dim = acts.shape[1]
    min_pos = max(args.min_pos, max(lags))
    args.exclude_sources = [x.strip() for x in args.exclude_sources.split(",") if x.strip()]
    rows = build_pairs(meta, config, min_pos, args.keep_whitespace, config["model"],
                       drop_punct=args.drop_punct, exclude_sources=args.exclude_sources)
    print(f"[data] {len(rows)} windows (position >= {min_pos}), device {device}")

    split_rng = np.random.default_rng(0)
    n_docs = len(docs)
    val_docs = np.zeros(n_docs, dtype=bool)
    val_docs[split_rng.permutation(n_docs)[: max(1, int(n_docs * args.val_doc_frac))]] = True
    is_val = val_docs[meta["doc_id"][rows]]
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)
    print(f"[split] {len(train_idx)} train / {len(val_idx)} val windows")

    norm_factor = per_component_rms(acts, rows[train_idx])

    # u: sentpos_x_linepos, adopted 2026-09-29. src_x_pos (adopted 2026-09-28) was
    # withdrawn -- the encoder writes it into h (probe 0.733 vs majority 0.325).
    candidates = build_u_candidates(meta, rows, config["sources"],
                                    np.random.default_rng(0), token_tables(config["model"]),
                                grammar=load_syntax(args.run))
    doc_of_row = meta["doc_id"][rows].astype(np.int64)
    base_u, _, variant = args.u.partition("~")
    labels = candidates[base_u]["labels"]
    if variant == "matched":
        # Same distribution and autocorrelation as the candidate, no relation to the data.
        labels = time_shuffled_control(labels, doc_of_row, np.random.default_rng(5))
    elif variant:
        raise ValueError(f"unknown u variant: {variant!r}")
    print(f"[u] {args.u}, {labels.max() + 1} domains")

    centers = {
        "domain": (group_means(acts, rows, labels, int(labels.max()) + 1, norm_factor),
                   labels),
        "document": (group_means(acts, rows, doc_of_row, n_docs, norm_factor), doc_of_row),
        # No centering. "domain" writes u into the input (2026-09-29) and "document"
        # changes the preprocessing from the screen, so this is the one to compare against.
        "none": (np.zeros((1, acts.shape[1]), dtype=np.float32),
                 np.zeros(len(rows), dtype=np.int64)),
    }

    # A contiguous block of held-out rows, not a random subsample: the eps autocorrelation
    # needs neighbouring target tokens to both be present.
    eval_idx = val_idx[: args.n_eval]
    eval_doc = doc_of_row[eval_idx]
    eval_pos = meta["pos"][rows][eval_idx]
    probe_idx = np.sort(np.random.default_rng(3).choice(
        train_idx, size=min(args.n_eval, len(train_idx)), replace=False))

    runs, summaries, snapshots_by_condition = {}, {}, {}
    for n_lags in lags:
        for centering in centerings:
            table, ids = centers[centering]
            fetch = make_fetch(acts, rows, n_lags, norm_factor, table, ids)
            probe = make_probe(fetch, labels, probe_idx, eval_idx, eval_doc,
                               eval_pos, device)
            for seed in seeds:
                name = f"L{n_lags}_{centering}_s{seed}"
                model, stats, snaps = train_one(name, fetch, labels, train_idx, val_idx,
                                                n_lags, seed, args, device, probe)
                snapshots_by_condition.setdefault(f"L{n_lags}_{centering}", {})[seed] = snaps
                if args.save_models:
                    model_dir = Path(args.run) / "models"
                    model_dir.mkdir(exist_ok=True)
                    torch.save({"state_dict": model.state_dict(), "n_lags": n_lags,
                                "u": args.u, "centering": centering, "seed": seed,
                                "settings": {k: v for k, v in vars(args).items()}},
                               model_dir / f"{args.tag}_{name}.pt")
                _, h, eps = latents_and_eps(model, fetch, eval_idx, device)
                runs[name] = {
                    "h": h,
                    "M": model.get_M().detach().cpu().numpy().astype(np.float64),
                    "B": [B.detach().cpu().numpy().astype(np.float64)
                          for B in model.lag_matrices()],
                }
                stats["eps_acf"] = series_autocorrelation(eps, eval_doc, eval_pos, ACF_LAGS)
                stats["h_acf"] = series_autocorrelation(h, eval_doc, eval_pos, ACF_LAGS)
                stats["M_max_abs"] = float(np.abs(runs[name]["M"]).max())
                stats["B_max_abs"] = [float(np.abs(B).max()) for B in runs[name]["B"]]
                summaries[name] = stats
                print(f"  [{name}] eps ACF {stats['eps_acf']}")
                print(f"  [{name}] h   ACF {stats['h_acf']}")

    # Seed-to-seed differences set the floor; condition-to-condition differences are read
    # against it.
    comparisons = {"within_condition": [], "across_lags": [], "across_centering": []}
    for n_lags in lags:
        for centering in centerings:
            base = f"L{n_lags}_{centering}"
            if len(seeds) > 1:
                comparisons["within_condition"].append(
                    compare_runs(runs[f"{base}_s{seeds[0]}"], runs[f"{base}_s{seeds[1]}"], (f"{base}_s{seeds[0]}", f"{base}_s{seeds[1]}")))
    for centering in centerings:
        for seed in seeds:
            for a, b in zip(lags, lags[1:]):
                comparisons["across_lags"].append(
                    compare_runs(runs[f"L{a}_{centering}_s{seed}"], runs[f"L{b}_{centering}_s{seed}"], (f"L{a}_{centering}_s{seed}", f"L{b}_{centering}_s{seed}")))
    for n_lags in lags:
        for seed in seeds:
            for a, b in zip(centerings, centerings[1:]):
                comparisons["across_centering"].append(
                    compare_runs(runs[f"L{n_lags}_{a}_s{seed}"], runs[f"L{n_lags}_{b}_s{seed}"], (f"L{n_lags}_{a}_s{seed}", f"L{n_lags}_{b}_s{seed}")))

    # All seed pairs, at every snapshot: does M settle as training goes on?
    agreement_by_step = {}
    for condition, per_seed in snapshots_by_condition.items():
        if len(per_seed) < 2:
            continue
        n_snaps = min(len(v) for v in per_seed.values())
        trace = []
        for k in range(n_snaps):
            at_k = {sd: per_seed[sd][k] for sd in per_seed}
            agree = seed_agreement(at_k)
            trace.append({"step": next(iter(at_k.values()))["step"],
                          "median_corr_of_entries": agree["median_corr_of_entries"],
                          "median_h_match": agree["median_h_match"]})
        agreement_by_step[condition] = trace
        print(f"\n[{condition}] M agreement across {len(per_seed)} seeds, by step")
        print(f"{'step':>7} {'M agree':>8} {'h match':>8}")
        for t in trace:
            print(f"{t['step']:7d} {t['median_corr_of_entries']:8.3f} {t['median_h_match']:8.3f}")

    print(f"\n{'comparison':<34}{'max|ΔM|':>9}{'rel':>7}{'corr':>7}{'h match':>9}{'gauge':>7}")
    for group, entries in comparisons.items():
        print(f"-- {group}")
        for e in entries:
            print(f"{e['pair'][0] + ' vs ' + e['pair'][1]:<34}"
                  f"{e['max_abs_diff']:>9.3f}{e['relative_max_diff']:>7.2f}"
                  f"{e['corr_of_entries']:>7.2f}{e['mean_abs_corr']:>9.2f}"
                  f"{e['gauge_ratio']:>7.1f}")

    suffix = f"_{args.tag}" if args.tag else ""
    save_json(f"{args.run}/screening/screen_lag_h{args.h_dim}{suffix}.json", {
        "run": args.run,
        "settings": {k: v for k, v in vars(args).items()},
        "coefficients": COEFFS,
        "n_windows": int(len(rows)),
        "norm_factor": norm_factor,
        "runs": summaries,
        "M": {k: v["M"].tolist() for k, v in runs.items()},
        "B": {k: [B.tolist() for B in v["B"]] for k, v in runs.items()},
        "comparisons": comparisons,
        "M_agreement_by_step": agreement_by_step,
    })


if __name__ == "__main__":
    main()
