"""Co-occurrence versus the instantaneous causal matrix M, on a trained real-data model.

This is the application the real-data chapter is built around (2026-09-11): feature
co-occurrence does not tell apart
  (a) a direct effect,
  (b) carry-over from the previous token (both components respond to the same past), and
  (c) anything else that moves two components together,
whereas the model separates (a) into M and (b) into B. For every pair of latent components
the script reports three numbers side by side:

  raw   correlation of h_i and h_j at the same token        -- what co-occurrence sees
  inst  the same after removing what h_{t-1} explains (VAR(1) residuals, fitted here)
                                                            -- co-occurrence left once
                                                               carry-over is taken out
  M     the model's direct instantaneous effects M_ij and M_ji

and labels each pair: "direct" (an M edge), "carry-over" (raw co-occurrence that mostly
vanishes once the past is removed), or "unexplained" (instantaneous co-occurrence with no
M edge). Components are given readable descriptions by their most strongly activating
tokens at both ends, since the sign of each component is arbitrary.

Seed-to-seed agreement of M is *not* required here (decided with the supervisor,
2026-10-02); each saved model is analyzed on its own.

Usage:
    ../.venv/bin/python analyze_cooccur.py --run ../results/realdata/<run> --model <run>/models/<file>.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from extract_activations import load_run
from screen_gcl import build_pairs, latents_and_eps, per_component_rms, resolve_device
from screen_lag import MultiLagGCLSAE, make_fetch
from screening import save_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--model", required=True, nargs="+", help="one or more saved models")
    p.add_argument("--edge-threshold", type=float, default=0.1,
                   help="|M_ij| above this counts as a direct edge")
    p.add_argument("--carryover-ratio", type=float, default=0.5,
                   help="a pair is carry-over when |inst| < ratio * |raw|")
    p.add_argument("--min-raw", type=float, default=0.1,
                   help="pairs with |raw| below this are not called co-occurring")
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--tag", default="", help="suffix for the output file")
    p.add_argument("--context", type=int, default=6)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return p.parse_args()


def load_model(path, acts, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd, st = ckpt["state_dict"], ckpt["settings"]
    model = MultiLagGCLSAE(
        x_dim=acts.shape[1], h_dim=st["h_dim"], z_dim=st["z_dim"], U=sd["U"].numpy(),
        num_domains=sd["u_embedding.weight"].shape[0], hidden_dim=st["hidden_dim"],
        topk=st["h_dim"], M_mask="off_diag", M_scale=2.0, gcl_score_form="k1",
        gcl_neg_resample=True, n_lags=ckpt["n_lags"],
    )
    model.load_state_dict(sd)
    return model.to(device).eval(), ckpt


def correlation(a):
    return np.corrcoef(a.T)


def var1_residual(h_cur, h_prev):
    """Residual of a pooled linear VAR(1) h_t ~ h_{t-1}, fitted on the analysis rows."""
    design = np.concatenate([h_prev, np.ones((len(h_prev), 1))], axis=1)
    coef, *_ = np.linalg.lstsq(design, h_cur, rcond=None)
    return h_cur - design @ coef


def describe_components(h, rows, meta, tokenizer, top_k, context):
    """Most strongly activating tokens at both ends of each component, with context."""
    token_id, doc_id = meta["token_id"], meta["doc_id"]
    out = []
    for i in range(h.shape[1]):
        ends = {}
        for name, order in [("high", np.argsort(-h[:, i])), ("low", np.argsort(h[:, i]))]:
            items = []
            for k in order[:top_k]:
                r = rows[k]
                start = r
                while start > 0 and r - start < context and doc_id[start - 1] == doc_id[r]:
                    start -= 1
                left = tokenizer.decode(token_id[start:r].tolist())
                tok = tokenizer.decode([int(token_id[r])])
                items.append({"value": float(h[k, i]), "token": tok,
                              "context": f"{left}[[{tok}]]"})
            ends[name] = items
        out.append(ends)
    return out


def implied_covariance(M, eps):
    """Instantaneous covariance the model implies, and each noise source's share of it.

    With the past fixed, h_t = A eps_t + const where A = (I - M)^{-1}, so
        Cov_ij = sum_k A_ik A_jk sigma_k^2.
    Term k is what noise source k contributes to the co-occurrence of i and j: if k is
    neither i nor j it is a common cause; if k is i (or j) it is a path from i to j (or
    j to i), direct or through other components.
    """
    m = M.shape[0]
    A = np.linalg.inv(np.eye(m) - M)
    sigma2 = eps.var(axis=0)
    cov = A @ np.diag(sigma2) @ A.T
    sd = np.sqrt(np.diag(cov))
    terms = A[:, None, :] * A[None, :, :] * sigma2[None, None, :]   # (i, j, k)
    return cov / np.outer(sd, sd), terms


def explain(i, j, terms):
    """The noise source contributing most to the covariance of i and j, and how."""
    t = terms[i, j]
    k = int(np.argmax(np.abs(t)))
    share = float(abs(t[k]) / (np.abs(t).sum() + 1e-12))
    if k == i:
        how = f"path h{i}->h{j}"
    elif k == j:
        how = f"path h{j}->h{i}"
    else:
        how = f"common cause h{k}"
    return how, share


def classify(raw, inst, M, args, implied=None, terms=None):
    m = raw.shape[0]
    pairs = []
    for i in range(m):
        for j in range(i + 1, m):
            direct = max(abs(M[i, j]), abs(M[j, i])) > args.edge_threshold
            co = abs(raw[i, j]) >= args.min_raw
            if direct:
                label = "direct"
            elif co and abs(inst[i, j]) < args.carryover_ratio * abs(raw[i, j]):
                label = "carry-over"
            elif co and implied is not None and np.sign(implied[i, j]) == np.sign(inst[i, j]) \
                    and abs(implied[i, j]) >= 0.5 * abs(inst[i, j]):
                # No direct edge, but M accounts for the co-occurrence through other
                # components: the case co-occurrence alone cannot tell apart.
                how, _ = explain(i, j, terms)
                label = "common cause" if how.startswith("common") else "indirect path"
            elif co:
                label = "unexplained"
            else:
                label = "none"
            entry = {"pair": [i, j], "raw": float(raw[i, j]), "inst": float(inst[i, j]),
                     "M_ij": float(M[i, j]), "M_ji": float(M[j, i]), "label": label}
            if implied is not None:
                how, share = explain(i, j, terms)
                entry.update(implied=float(implied[i, j]), main_source=how, main_share=share)
            pairs.append(entry)
    return pairs


def main():
    args = parse_args()
    device = resolve_device(args.device)
    acts, meta, docs, config = load_run(args.run)
    tokenizer = AutoTokenizer.from_pretrained(config["model"])

    results = {}
    for model_path in args.model:
        model, ckpt = load_model(model_path, acts, device)
        st, n_lags = ckpt["settings"], ckpt["n_lags"]
        rows = build_pairs(meta, config, max(st["min_pos"], n_lags), st["keep_whitespace"],
                           config["model"], drop_punct=st.get("drop_punct", False))
        # Same document split as training, so the analysis is on held-out documents.
        n_docs = len(docs)
        val_docs = np.zeros(n_docs, dtype=bool)
        val_docs[np.random.default_rng(0).permutation(n_docs)[
            : max(1, int(n_docs * st["val_doc_frac"]))]] = True
        is_val = val_docs[meta["doc_id"][rows]]
        train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
        norm_factor = per_component_rms(acts, rows[train_idx])
        fetch = make_fetch(acts, rows, n_lags, norm_factor,
                           np.zeros((1, acts.shape[1]), dtype=np.float32),
                           np.zeros(len(rows), dtype=np.int64))

        h_prev, h_cur, eps = latents_and_eps(model, fetch, val_idx, device)
        raw = correlation(h_cur)
        inst = correlation(var1_residual(h_cur, h_prev))
        M = model.get_M().detach().cpu().numpy()
        B = [b.detach().cpu().numpy() for b in model.lag_matrices()]
        implied, terms = implied_covariance(M, eps)
        off = ~np.eye(len(M), dtype=bool)
        fit = float(np.corrcoef(implied[off], inst[off])[0, 1])
        pairs = classify(raw, inst, M, args, implied, terms)
        comps = describe_components(h_cur, rows[val_idx], meta, tokenizer, args.top_k,
                                    args.context)

        name = Path(model_path).stem
        results[name] = {"n_rows": int(len(val_idx)), "raw": raw.tolist(), "inst": inst.tolist(),
                         "implied": implied.tolist(), "implied_vs_inst_fit": fit,
                         "M": M.tolist(), "B": [b.tolist() for b in B], "pairs": pairs,
                         "components": comps}

        print(f"\n===== {name} ({len(val_idx)} held-out tokens) =====")
        print("M (row i <- column j):")
        print(np.array2string(M, precision=2, suppress_small=True))
        print(f"model-implied vs observed instantaneous correlation (off-diagonal): r = {fit:.3f}")
        print(f"{'pair':>6} {'raw':>7} {'inst':>7} {'implied':>8} {'M_ij':>7} {'M_ji':>7}  "
              f"{'label':<14} main source (share)")
        for p in pairs:
            print(f"{p['pair'][0]}-{p['pair'][1]:>3} {p['raw']:7.3f} {p['inst']:7.3f} "
                  f"{p['implied']:8.3f} {p['M_ij']:7.3f} {p['M_ji']:7.3f}  {p['label']:<14} "
                  f"{p['main_source']} ({p['main_share']:.2f})")
        for i, ends in enumerate(comps):
            hi = " | ".join(repr(x["token"]) for x in ends["high"][:8])
            lo = " | ".join(repr(x["token"]) for x in ends["low"][:8])
            print(f"h{i} high: {hi}")
            print(f"h{i} low : {lo}")

    out = Path(args.run) / "screening" / f"cooccur_vs_M{args.tag}.json"
    save_json(out, results)
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
