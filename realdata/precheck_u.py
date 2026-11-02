"""Pre-check of auxiliary-variable candidates on an already-trained model (no retraining).

GCL can only tell components apart along directions in which the noise scale changes with u
in different ways for different components (A3). The trained model found only about half of
its components separated (2026-10-11). Before retraining with a new u, this script asks of
each candidate, using the model's eps-hat:

  - how many independent directions of scale variation across the candidate's domains rise
    above a shuffled-u null (singular values of the domain-centred log-scale matrix above
    the 95% point of the null's largest singular value);
  - the A3 smallest singular value (screening.sv_condition);
  - how readable u_t is from the model's own h_{t-1} (linear probe, held-out documents)
    against the majority rate -- a candidate that is already easy to read is easy for the
    encoder to write into h (the degenerate solution).

The eps-hat of the training documents is used for the scale statistics (more tokens per
domain); the probe is fitted on training documents and scored on held-out ones. Candidates
built from syntax_labels.npz (prev_pos, clause_open, tense_last) are added to the existing
ones.

Usage:
    ../.venv/bin/python precheck_u.py --run ../results/realdata/<run> \
        --model <run>/models/nopunct_L1_none_s0.pt [...]
"""

import argparse
from pathlib import Path

import numpy as np

from analyze_cooccur import load_model
from check_identifiability import centred_svals, log_scales
from extract_activations import load_run
from screen_gcl import build_pairs, latents_and_eps, per_component_rms, resolve_device
from screen_lag import make_fetch
from screening import (build_u_candidates, normalize_scales, save_json, sv_condition,
                       token_tables, u_probe, domain_scales)

BASE = "sent_x_line_x_prevsyn"


def combine(*labels):
    out = np.zeros(len(labels[0]), dtype=np.int64)
    for lab in labels:
        out = out * (int(lab.max()) + 1) + lab
    return np.unique(out, return_inverse=True)[1]


def syntax_candidates(run, rows, cands):
    s = np.load(Path(run) / "syntax_labels.npz")
    prev_pos = s["prev_pos"][rows].astype(np.int64)
    clause = s["clause_open"][rows].astype(np.int64)
    tense = s["tense_last"][rows].astype(np.int64)
    base, sentline = cands[BASE]["labels"], cands["sentpos_x_linepos"]["labels"]
    return {
        "prev_pos": prev_pos,
        "sent_x_line_x_prevpos": combine(sentline, prev_pos),
        "base_x_clause": combine(base, clause),
        "base_x_tense": combine(base, tense),
        "sent_x_line_x_prevpos_x_clause": combine(sentline, prev_pos, clause),
        "base_x_clause_x_tense": combine(base, clause, tense),
    }


def evaluate(eps, labels, h_prev_tr, u_tr, h_prev_te, u_te, args, rng):
    n_dom = int(labels.max()) + 1
    logb, counts, scale, all_counts = log_scales(eps, labels, n_dom, args.min_count)
    sv = centred_svals(logb, counts)
    null_max = []
    for _ in range(args.n_null):
        lb, c, _, _ = log_scales(eps, rng.permutation(labels), n_dom, args.min_count)
        null_max.append(centred_svals(lb, c)[0])
    thr = float(np.percentile(null_max, 95))
    a3 = sv_condition(normalize_scales(scale, all_counts), all_counts, args.min_count)
    probe = u_probe(h_prev_tr, u_tr, h_prev_te, u_te)
    return {"n_domains": n_dom, "n_domains_used": int(len(counts)), "singular_values": sv.tolist(),
            "null_max_p95": thr, "n_above_null": int((sv > thr).sum()),
            "a3_sigma_min": a3["sigma_min"], "a3_rank": a3["rank"],
            "probe": probe, "probe_ratio": probe["accuracy"] / probe["majority"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--model", required=True, nargs="+")
    p.add_argument("--min-count", type=int, default=200)
    p.add_argument("--n-null", type=int, default=100)
    p.add_argument("--n-probe", type=int, default=40_000)
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = p.parse_args()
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
                                   token_tables(config["model"]))
        labels_by_name = {BASE: cands[BASE]["labels"], "sentpos_x_linepos": cands["sentpos_x_linepos"]["labels"]}
        labels_by_name.update(syntax_candidates(args.run, rows, cands))
        n_docs = len(docs)
        val_docs = np.zeros(n_docs, dtype=bool)
        val_docs[np.random.default_rng(0).permutation(n_docs)[: max(1, int(n_docs * st["val_doc_frac"]))]] = True
        is_val = val_docs[meta["doc_id"][rows]]
        train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
        norm = per_component_rms(acts, rows[train_idx])
        fetch = make_fetch(acts, rows, n_lags, norm, np.zeros((1, acts.shape[1]), dtype=np.float32),
                           np.zeros(len(rows), dtype=np.int64))
        h_prev_tr, _, eps_tr = latents_and_eps(model, fetch, train_idx, device)
        h_prev_te, _, _ = latents_and_eps(model, fetch, val_idx, device)
        ptr = rng.choice(len(train_idx), size=min(args.n_probe, len(train_idx)), replace=False)
        name = Path(model_path).stem
        results[name] = {}
        print(f"\n===== {name} ({len(train_idx)} training tokens for scales) =====")
        print(f"{'candidate':34s} {'dom':>4s} {'used':>4s} {'above null':>10s}  singular values (top 6)          "
              f"{'A3 smin':>7s} {'probe/major':>12s}")
        for cname, lab in labels_by_name.items():
            r = evaluate(eps_tr, lab[train_idx], h_prev_tr[ptr], lab[train_idx][ptr],
                         h_prev_te, lab[val_idx], args, rng)
            results[name][cname] = r
            print(f"{cname:34s} {r['n_domains']:4d} {r['n_domains_used']:4d} {r['n_above_null']:5d}/{len(r['singular_values'])}"
                  f"     {np.round(r['singular_values'][:6], 3)}  {r['a3_sigma_min']:7.3f} "
                  f"{r['probe']['accuracy']:.3f}/{r['probe']['majority']:.3f} ({r['probe_ratio']:.1f}x)")
    out = Path(args.run) / "screening" / f"precheck_u{args.tag}.json"
    save_json(out, results)
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
