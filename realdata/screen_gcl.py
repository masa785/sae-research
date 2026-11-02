"""Train the actual GCL-SAE briefly on real activations, once per u candidate.

This is the direct screen: the criterion is the one established on synthetic data
(synthetic/CLAUDE.md) -- if gcl_loss sits at ln 4 = 1.3863 the GCL term learned
nothing, while 1.32-1.36 means it is working. The shuffled-u control must stay at
ln 4; if it does not, the drop is an artifact rather than evidence about u.

Two differences from the synthetic protocol, both deliberate:
  - U is a fresh random orthonormal matrix. Real data has no true U, and the encoder
    is free to place h anywhere as long as U has full rank, so this only fixes a basis.
  - No burn-in. A token at position t already carries its whole document context,
    which is what length=5 burn-in buys on synthetic data (h_0 variance).

Loss coefficients are held constant from step 0 (paper_min_delta values). The GCL
coefficient must never be 0 even briefly: weight decay collapses the scorer into a
zero-gradient stationary point it never recovers from (RESEARCH_LOG 2026-07-21).

Usage:
    ../.venv/bin/python screen_gcl.py --run ../results/realdata/<run> --steps 3000
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "synthetic"))
from gcl_sae.data import generate_orthonormal_U  # noqa: E402
from gcl_sae.losses import innovation_penalty, notears_acyclicity_penalty  # noqa: E402
from gcl_sae.model import OvercompleteTemporalCausalGCLSAE  # noqa: E402

from compare_m import seed_agreement  # noqa: E402
from extract_activations import load_run  # noqa: E402
from screening import load_syntax, build_u_candidates, save_json  # noqa: E402
from screening import series_autocorrelation, time_shuffled_control  # noqa: E402
from screening import acf_split, label_persistence, token_tables, u_probe  # noqa: E402

LN4 = math.log(4.0)
ACF_LAGS = [1, 2, 4, 8]
COEFFS = {  # paper_min_delta.yaml, held constant (no warmup)
    "kl_div": 0.1,
    "M_sparsity": 1e-3,
    "B_sparsity": 1e-3,
    "z_sparsity": 1e-4,
    "gcl": 0.5,
    "notears": 1.0,
}


def notears_penalty(M):
    """NOTEARS penalty, evaluated on CPU: matrix_exp has no MPS kernel. M is (h_dim, h_dim)."""
    if M.device.type == "mps":
        return notears_acyclicity_penalty(M.cpu()).to(M.device)
    return notears_acyclicity_penalty(M)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    p.add_argument("--keep-whitespace", action="store_true",
                   help="keep whitespace tokens as window targets (they carry massive activations)")
    p.add_argument("--center-by-u", action="store_true",
                   help="DO NOT USE for screening (2026-09-29): subtracting a u-specific mean "
                        "writes u into the input. With weight decay 0 a control u unrelated to "
                        "the data reaches gap +1.00 centered vs +0.01 uncentered; with the default "
                        "weight decay training collapses instead. Kept only to reproduce 9/28.")
    p.add_argument("--candidates",
                   default="sentpos,linepos,sentpos_x_linepos,src_x_pos,random")
    p.add_argument("--matched-control", action="store_true",
                   help="also train on a control whose u keeps the candidate's "
                        "temporal structure but loses its alignment to the data")
    p.add_argument("--innovation", type=float, default=0.0,
                   help="coefficient of the A2 innovation penalty, corr(eps_t, h_(t-1))^2 "
                        "(gcl_sae/losses.py). Zero at the true solution; aimed at the "
                        "degenerate one found on 2026-09-29. 0 reproduces earlier runs.")
    p.add_argument("--seeds", default="0,1,2",
                   help="one model per seed per candidate; single-seed rankings were "
                        "shown not to be reproducible (2026-09-28)")
    p.add_argument("--n-eval", type=int, default=40_000,
                   help="held-out target rows used for the eps / h autocorrelation")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    return p.parse_args()


def resolve_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Characters that make a token "punctuation only" (2026-10-04). Code operators such as
# + = { } < > ! are deliberately not here: they showed up as content-bearing axes, while
# these delimiters took over the latent components (the same delimiter dominance as the
# top principal directions, 2026-09-28).
PUNCT_CHARS = set(".,;:!?'\"`/\\()[]-–—…、。！？・")


def build_pairs(meta, config, min_pos, keep_whitespace, model_name, drop_punct=False,
                exclude_sources=None):
    """Rows usable as window targets: same document, position >= min_pos.

    Whitespace-only targets are dropped unless keep_whitespace; with drop_punct, targets
    made only of punctuation (PUNCT_CHARS) are dropped too. Only the target is filtered --
    the token before it can still be anything, since the window keeps the real sequence.
    exclude_sources (names from config["sources"]) drops whole documents of those sources.
    """
    pos = meta["pos"]
    usable = pos >= min_pos
    if exclude_sources:
        drop = [config["sources"].index(name) for name in exclude_sources]
        usable &= ~np.isin(meta["source_id"], drop)
    if not keep_whitespace or drop_punct:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        texts = {i: tokenizer.convert_tokens_to_string([tok])
                 for tok, i in tokenizer.get_vocab().items()}
        if not keep_whitespace:
            whitespace = [i for i, t in texts.items() if not t.strip()]
            usable &= ~np.isin(meta["token_id"], whitespace)
        if drop_punct:
            punct = [i for i, t in texts.items()
                     if t.strip() and set(t.strip()) <= PUNCT_CHARS]
            usable &= ~np.isin(meta["token_id"], punct)
    return np.flatnonzero(usable)


def per_component_rms(acts, rows, chunk=50_000):
    """Single scalar putting the activations on a per-component scale of ~1."""
    total, count = 0.0, 0
    for start in range(0, len(rows), chunk):
        block = np.asarray(acts[rows[start : start + chunk]], dtype=np.float64)
        total += (block**2).sum()
        count += block.size
    return float(np.sqrt(total / count))


def make_fetch(acts, rows, norm_factor, domain_means, labels):
    """Windows (x_{t-1}, x_t) for target rows, normalized and optionally centered."""

    def fetch(idx):
        target = rows[idx]
        pair = np.stack([np.asarray(acts[target - 1], dtype=np.float32),
                         np.asarray(acts[target], dtype=np.float32)], axis=1)
        pair /= norm_factor
        if domain_means is not None:
            pair -= domain_means[labels[idx]][:, None, :]
        return pair

    return fetch


@torch.no_grad()
def latents_and_eps(model, x_pairs, rows, device, batch=8192):
    """(h_{t-1}, h_t, eps_hat) on the given rows. No gradients, eval mode.

    h_{t-1} is the latest lag of the window, i.e. what the A4 probe asks about; it works
    for any number of lags since the window's last two rows are always t-1 and t.
    """
    model.eval()
    prev_out, cur_out, eps_out = [], [], []
    for start in range(0, len(rows), batch):
        x = torch.as_tensor(x_pairs(rows[start : start + batch]),
                            dtype=torch.float32, device=device)
        _, h = model.encode(x.reshape(-1, x.shape[-1]))
        h = h.reshape(x.shape[0], x.shape[1], -1)
        prev_out.append(h[:, -2, :].cpu().numpy())
        cur_out.append(h[:, -1, :].cpu().numpy())
        eps_out.append(model.estimate_prior(h).cpu().numpy())
    model.train()
    return np.concatenate(prev_out), np.concatenate(cur_out), np.concatenate(eps_out)


def diagnose(model, fetch, labels, probe_idx, eval_idx, eval_doc, eval_pos, device, seed):
    """Everything that separates a real u effect from the encoder manufacturing one.

    - eps_acf / h_acf: lag 1,2,4,8 autocorrelation (A2), as before
    - eps_acf_split:   lag-1 eps ACF split into within-document and offset parts
    - h_probe:         u read off the model's own h_{t-1} and h_t (A4, the version that
                       can actually fail -- see screening.u_probe)
    """
    te_prev, te_cur, eps = latents_and_eps(model, fetch, eval_idx, device)
    tr_prev, tr_cur, _ = latents_and_eps(model, fetch, probe_idx, device)
    return te_cur, {
        "eps_acf": series_autocorrelation(eps, eval_doc, eval_pos, ACF_LAGS),
        "h_acf": series_autocorrelation(te_cur, eval_doc, eval_pos, ACF_LAGS),
        "eps_acf_split": acf_split(eps, eval_doc, eval_pos, np.random.default_rng(seed + 9)),
        "h_probe": {
            "prev": u_probe(tr_prev, labels[probe_idx], te_prev, labels[eval_idx]),
            "cur": u_probe(tr_cur, labels[probe_idx], te_cur, labels[eval_idx]),
        },
    }


def aggregate(per_seed):
    """Median and spread across seeds. The spread is the part 2026-09-28 was missing."""
    def stats(values):
        values = [v for v in values if v is not None]
        return {"median": float(np.median(values)),
                "min": float(np.min(values)), "max": float(np.max(values))}

    runs = per_seed.values()
    return {
        "gap": stats([r["gap_to_ln4"] for r in runs]),
        "eps_acf1": stats([r["eps_acf"]["1"] for r in runs]),
        "eps_acf_within": stats([r["eps_acf_split"]["within"] for r in runs]),
        "eps_acf_offset": stats([r["eps_acf_split"]["offset_floor"] for r in runs]),
        "h_acf1": stats([r["h_acf"]["1"] for r in runs]),
        "h_probe_prev": stats([r["h_probe"]["prev"]["accuracy"] for r in runs]),
        "h_probe_majority": stats([r["h_probe"]["prev"]["majority"] for r in runs]),
        "recon": stats([r["final_val_recon"] for r in runs]),
    }


def evaluate(model, x_pairs, u_labels, rows, batch_size, device, n_batches, rng):
    """Mean gcl / recon loss over random held-out batches, without gradients."""
    model.eval()
    gcl_total, recon_total = 0.0, 0.0
    with torch.no_grad():
        for _ in range(n_batches):
            idx = rng.choice(len(rows), size=batch_size, replace=False)
            x = torch.as_tensor(x_pairs(idx), dtype=torch.float32, device=device)
            u = torch.as_tensor(u_labels[idx], dtype=torch.long, device=device)
            out = model(x, u)
            gcl_total += out["gcl_loss"].item()
            recon_total += F.mse_loss(out["x_hat"], x).item()
    model.train()
    return gcl_total / n_batches, recon_total / n_batches


def train_one(name, labels, acts, rows, train_idx, val_idx, args, device, norm_factor,
              domain_means, seed):
    """Train one model for one u candidate and one seed, and return the loss trace."""
    n_domains = int(labels.max()) + 1
    torch.manual_seed(seed)
    np.random.seed(seed)

    U = generate_orthonormal_U(args.z_dim, args.h_dim)
    model = OvercompleteTemporalCausalGCLSAE(
        x_dim=acts.shape[1], h_dim=args.h_dim, z_dim=args.z_dim, U=U,
        num_domains=n_domains, hidden_dim=args.hidden_dim, topk=args.topk or args.h_dim,
        M_mask="off_diag", M_scale=2.0, gcl_score_form="k1", gcl_neg_resample=True,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    fetch = make_fetch(acts, rows, norm_factor, domain_means, labels)

    rng = np.random.default_rng(seed)
    eval_rng = np.random.default_rng(seed + 1)
    history = []
    start = time.time()
    for step in range(args.steps):
        idx = rng.choice(len(train_idx), size=args.batch_size, replace=False)
        idx = train_idx[idx]
        x = torch.as_tensor(fetch(idx), dtype=torch.float32, device=device)
        u = torch.as_tensor(labels[idx], dtype=torch.long, device=device)

        optimizer.zero_grad()
        out = model(x, u)
        M_current = model.get_M()
        loss = (
            F.mse_loss(out["x_hat"], x)
            + COEFFS["kl_div"] * torch.abs(out["eps_hat"]).mean()
            + COEFFS["M_sparsity"] * torch.abs(M_current).sum()
            + COEFFS["B_sparsity"] * torch.abs(model.B).sum()
            + COEFFS["z_sparsity"] * torch.abs(out["z_hat"]).mean()
            + COEFFS["gcl"] * out["gcl_loss"]
            + COEFFS["notears"] * notears_penalty(M_current)
            + args.innovation * innovation_penalty(out["eps_hat"], out["h_hat"][:, 0, :])
        )
        loss.backward()
        optimizer.step()

        if step % 250 == 0 or step == args.steps - 1:
            val_gcl, val_recon = evaluate(model, fetch, labels, val_idx, args.batch_size,
                                          device, 5, eval_rng)
            history.append({
                "step": step,
                "train_gcl": out["gcl_loss"].item(),
                "val_gcl": val_gcl,
                "val_recon": val_recon,
                "loss": loss.item(),
            })
            print(f"  [{name}] step {step:5d} train_gcl {out['gcl_loss'].item():.4f} "
                  f"val_gcl {val_gcl:.4f} (ln4 - val = {LN4 - val_gcl:+.4f}) recon {val_recon:.4f}")

    final = history[-1]
    return model, {
        "n_domains": n_domains,
        "history": history,
        "final_val_gcl": final["val_gcl"],
        "gap_to_ln4": LN4 - final["val_gcl"],
        "final_val_recon": final["val_recon"],
        "elapsed_sec": round(time.time() - start, 1),
    }


def main():
    args = parse_args()
    device = resolve_device(args.device)
    rng = np.random.default_rng(args.seed)

    acts, meta, docs, config = load_run(args.run)
    rows = build_pairs(meta, config, args.min_pos, args.keep_whitespace, config["model"])
    print(f"[data] {len(rows)} usable windows out of {acts.shape[0]} tokens, device {device}")

    # Split by document so that held-out windows share no document with training.
    n_docs = len(docs)
    perm = rng.permutation(n_docs)
    n_val = max(1, int(n_docs * args.val_doc_frac))
    val_docs = np.zeros(n_docs, dtype=bool)
    val_docs[perm[:n_val]] = True
    is_val = val_docs[meta["doc_id"][rows]]
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)
    print(f"[split] {len(train_idx)} train / {len(val_idx)} val windows "
          f"({n_docs - n_val}/{n_val} documents)")

    norm_factor = per_component_rms(acts, rows[train_idx])
    print(f"[scale] dividing activations by {norm_factor:.3f} (per-component RMS on training rows)")

    candidates = build_u_candidates(meta, rows, config["sources"], rng,
                                    token_tables(config["model"]),
                                grammar=load_syntax(args.run))
    wanted = [c.strip() for c in args.candidates.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    # A contiguous block of held-out rows: the eps autocorrelation needs neighbouring
    # target tokens to both be present.
    doc_of_row = meta["doc_id"][rows].astype(np.int64)
    eval_idx = val_idx[: args.n_eval]
    # Rows the A4 probe is fitted on: training documents, so the probe is scored on
    # documents it never saw.
    probe_idx = np.sort(np.random.default_rng(args.seed + 3).choice(
        train_idx, size=min(args.n_eval, len(train_idx)), replace=False))
    eval_doc = doc_of_row[eval_idx]
    eval_pos = meta["pos"][rows][eval_idx]

    results = {}
    for name in wanted:
        labels = candidates[name]["labels"]
        domain_means = None
        if args.center_by_u:
            n_domains = int(labels.max()) + 1
            domain_means = np.zeros((n_domains, acts.shape[1]), dtype=np.float32)
            for k in range(n_domains):
                sel = train_idx[labels[train_idx] == k]
                if len(sel) == 0:
                    continue
                block = np.asarray(acts[rows[sel]], dtype=np.float64) / norm_factor
                domain_means[k] = block.mean(axis=0)
        print(f"[{name}] {int(labels.max()) + 1} domains")
        variants = {"real": labels}
        if args.matched_control:
            variants["matched"] = time_shuffled_control(labels, doc_of_row, rng)

        for variant, variant_labels in variants.items():
            key = name if variant == "real" else f"{name}~matched"
            fetch = make_fetch(acts, rows, norm_factor, domain_means, variant_labels)
            per_seed, fitted = {}, {}
            for seed in seeds:
                model, res = train_one(f"{key}/s{seed}", variant_labels, acts, rows,
                                       train_idx, val_idx, args, device, norm_factor,
                                       domain_means, seed)
                # The gap alone cannot tell a real scale modulation from the encoder
                # manufacturing one (2026-09-28/29), so measure what separates them.
                h_eval, diag = diagnose(model, fetch, variant_labels, probe_idx, eval_idx,
                                        eval_doc, eval_pos, device, seed)
                res.update(diag)
                fitted[str(seed)] = {
                    "h": h_eval,
                    "M": model.get_M().detach().cpu().numpy().astype(np.float64),
                    "B": [model.B.detach().cpu().numpy().astype(np.float64)],
                }
                split, probe = res["eps_acf_split"], res["h_probe"]["prev"]
                print(f"[{key}/s{seed}] gap {res['gap_to_ln4']:+.4f} "
                      f"eps_acf within {split['within']:.3f} offset {split['offset_floor']:.3f} "
                      f"| u<-h_prev {probe['accuracy']:.3f} (majority {probe['majority']:.3f})")
                per_seed[str(seed)] = res
            # M must agree across seeds before anything built on it can be read.
            agreement = seed_agreement(fitted)
            results[key] = {"n_domains": int(variant_labels.max()) + 1,
                            "persistence": label_persistence(variant_labels, doc_of_row,
                                                             meta["pos"][rows]),
                            "M_seed_agreement": agreement,
                            "M": {s: f["M"].tolist() for s, f in fitted.items()},
                            "seeds": per_seed, **aggregate(per_seed)}

    # The shuffled-u control sets the noise floor: a finite batch lets the scorer shave a
    # little off ln 4 even when u carries nothing, so only the gap relative to it counts.
    control = results.get("random", {}).get("gap", {}).get("median")
    for res in results.values():
        res["gap_ratio_vs_random"] = (res["gap"]["median"] / control) if control else None

    suffix = "".join(["_ws" if args.keep_whitespace else "", "_centered" if args.center_by_u else "",
                      f"_{args.tag}" if args.tag else ""])
    save_json(f"{args.run}/screening/screen_gcl_h{args.h_dim}{suffix}.json", {
        "run": args.run,
        "ln4": LN4,
        "settings": vars(args),
        "device": str(device),
        "n_windows": int(len(rows)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "norm_factor": norm_factor,
        "coefficients": COEFFS,
        "candidates": results,
    })

    print(f"\nmedian over {len(seeds)} seeds (innovation={args.innovation}). "
          f"hold = P(u_t == u_(t-1)); u<-h_prev = A4 probe on the model's own h_(t-1) "
          f"(majority rate in brackets); M agree = correlation of M's entries across seed "
          f"pairs after alignment (h match = how well the coordinates correspond).")
    print(f"{'u':26s} {'dom':>4s} {'hold':>6s} {'gap':>22s} {'acf within':>11s} "
          f"{'acf offset':>11s} {'u<-h_prev':>16s} {'M agree':>8s} {'h match':>8s}")
    for name, res in results.items():
        g = res["gap"]
        hold = res["persistence"]
        agree = res["M_seed_agreement"]
        print(f"{name:26s} {res['n_domains']:4d} "
              f"{('-' if hold is None else f'{hold:6.3f}')} "
              f"{g['median']:+8.3f} [{g['min']:+.3f},{g['max']:+.3f}] "
              f"{res['eps_acf_within']['median']:11.3f} "
              f"{res['eps_acf_offset']['median']:11.3f} "
              f"{res['h_probe_prev']['median']:8.3f} ({res['h_probe_majority']['median']:.3f}) "
              + (f"{agree['median_corr_of_entries']:8.3f} {agree['median_h_match']:8.3f}"
                 if agree else f"{'-':>8s} {'-':>8s}"))

    if args.matched_control:
        print(f"\n{'u':26s} {'gap real':>9s} {'gap matched':>12s} {'excess':>8s}")
        for name, res in results.items():
            control_key = f"{name}~matched"
            if control_key not in results:
                continue
            real = res["gap"]["median"]
            matched = results[control_key]["gap"]["median"]
            print(f"{name:26s} {real:+9.3f} {matched:+12.3f} {real - matched:+8.3f}")
        # Corrected 2026-09-29: the control borrows another document's u sequence, which
        # keeps u's autocorrelation but also removes "u is predictable from this
        # document's content" -- the very thing the encoder exploits. So the excess is
        # NOT the genuine modulation; it bounds out artifacts of u's marginal and
        # autocorrelation only. The control's value is as a paired baseline for the
        # probe and the ACF, where it isolates what the alignment itself causes.
        print("\nThe control keeps u's distribution and autocorrelation and drops its "
              "relation to the\ncontent. The excess rules out artifacts of those two only; "
              "it is not the genuine\nmodulation. Read the probe and ACF against the "
              "control to see what the alignment causes.")


if __name__ == "__main__":
    main()
