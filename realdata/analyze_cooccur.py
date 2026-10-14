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
import csv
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
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--tag", default="", help="suffix for the output file")
    p.add_argument("--csv", action="store_true",
                   help="also write CSVs per model, with the columns of examples/analyze_ckpt.py plus the "
                        "tokens each component responds to, so relations can be read as words")
    p.add_argument("--min-count", type=int, default=20,
                   help="token types seen fewer times than this are not used to describe components")
    p.add_argument("--label-tokens", type=int, default=6,
                   help="tokens per end used in the label columns of the CSVs")
    p.add_argument("--context", type=int, default=6)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return p.parse_args()


def load_model(path, acts, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd, st = ckpt["state_dict"], ckpt["settings"]
    model = MultiLagGCLSAE(
        x_dim=acts.shape[1], h_dim=st["h_dim"], z_dim=st["z_dim"], U=sd["U"].numpy(),
        num_domains=sd["u_embedding.weight"].shape[0], hidden_dim=st["hidden_dim"],
        topk=st.get("topk") or st["h_dim"], M_mask="off_diag", M_scale=2.0, gcl_score_form="k1",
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


def describe_by_type(h, rows, meta, tokenizer, min_count, top):
    """Each component described by its typical tokens, not its extremes (2026-10-07).

    For every token type seen at least min_count times among the analysed rows, average the
    component's standardized value over its occurrences, then list the types with the highest
    and lowest averages. The extremes are the rarest 0.1% of tokens and are dominated by odd
    symbols; averages over repeated occurrences show where ordinary words sit on the axis.
    """
    z = (h - h.mean(0)) / h.std(0)
    ids = meta["token_id"][rows]
    types, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    sums = np.zeros((len(types), z.shape[1]))
    np.add.at(sums, inverse, z)
    means = sums / counts[:, None]
    keep = counts >= min_count
    t, mu, c = types[keep], means[keep], counts[keep]
    out = []
    for i in range(z.shape[1]):
        order = np.argsort(mu[:, i])
        pick = lambda idx: [{"token": tokenizer.decode([int(t[k])]), "mean": float(mu[k, i]),
                             "count": int(c[k])} for k in idx]
        out.append({"high": pick(order[::-1][:top]), "low": pick(order[:top])})
    return out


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


def visible(token):
    """Make leading/trailing spaces visible in a CSV cell (U+2423)."""
    return token.replace(" ", "\u2423").replace("\n", "\\n")


def component_labels(comps, n):
    """'high: a | b | c  /  low: d | e | f' for each component."""
    def distinct(items):
        seen, picked = set(), []
        for x in items:
            if x["token"] not in seen:
                seen.add(x["token"]); picked.append(visible(x["token"]))
            if len(picked) == n:
                break
        return " | ".join(picked)

    # Distinct tokens: the same token often fills most of the top list ('> | > | >').
    return [{"high": distinct(ends["high"]), "low": distinct(ends["low"])} for ends in comps]


def write_csv(path, rows, fieldnames):
    # utf-8-sig: the byte-order mark makes Excel read the file as UTF-8 (2026-10-07).
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                         for r in rows)


def edge_rows(matrix, relation_type, labels, include_self, lag=None):
    """All edges of a matrix (row = target, column = source), strongest first."""
    m = matrix.shape[0]
    cells = [(t, s_) for t in range(m) for s_ in range(m) if include_self or t != s_]
    cells.sort(key=lambda ts: -abs(matrix[ts[0], ts[1]]))
    rows = []
    for rank, (t, s_) in enumerate(cells, start=1):
        row = {"rank": rank, "relation_type": relation_type,
               "source_feature": s_, "target_feature": t,
               "weight": float(matrix[t, s_]), "abs_weight": float(abs(matrix[t, s_])),
               "source_high_tokens": labels[s_]["high"], "source_low_tokens": labels[s_]["low"],
               "target_high_tokens": labels[t]["high"], "target_low_tokens": labels[t]["low"]}
        if lag is not None:
            row["lag"] = lag
        rows.append(row)
    return rows


def group(ends, end, n):
    """A readable word group: the n most typical tokens at one end, spaces stripped."""
    words = []
    for x in ends[end]:
        w = x["token"].strip() or repr(x["token"])
        if w not in words:
            words.append(w)
        if len(words) == n:
            break
    return " / ".join(words)


def relation_rows(matrix, typical, kind, threshold, n_words):
    """One row per edge, read as word group -> word group (in the style of Song et al. Table 3).

    A component is an axis with a word group at each end. An edge j -> i with weight w says
    that moving component j toward its first group moves component i toward its first group if
    w > 0, toward its second group if w < 0 (and the mirror image for the other end). Flipping
    the sign of a component swaps its two groups and the sign of w together, so the reading is
    the same whichever sign the model happened to learn.
    """
    m = matrix.shape[0]
    rows = []
    for i in range(m):
        for j in range(m):
            if (kind == "instantaneous" and i == j) or abs(matrix[i, j]) <= threshold:
                continue
            w = float(matrix[i, j])
            cause, effect = group(typical[j], "high", n_words), group(typical[i], "high" if w > 0 else "low", n_words)
            cause2, effect2 = group(typical[j], "low", n_words), group(typical[i], "low" if w > 0 else "high", n_words)
            rows.append({"種類": "同じトークン内(M)" if kind == "instantaneous" else "1つ前のトークンから(B)",
                         "原因の成分": j, "結果の成分": i, "係数": round(abs(w), 3),
                         "原因の語群": cause, "→ 結果の語群": effect,
                         "(逆側)原因の語群": cause2, "(逆側)→ 結果の語群": effect2})
    rows.sort(key=lambda r: -r["係数"])
    for rank, r in enumerate(rows, start=1):
        r["順位"] = rank
    return rows


def plot_square(matrix, typical, title, path, diag_blank=True, n_words=3, directed=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
    m = matrix.shape[0]
    shown = matrix.astype(float).copy()
    if diag_blank:
        np.fill_diagonal(shown, np.nan)
    labels = [f"{k}: {group(typical[k], 'high', n_words)}\n⇄ {group(typical[k], 'low', n_words)}"
              for k in range(m)]
    vmax = np.nanmax(np.abs(shown)) or 1.0
    fig, ax = plt.subplots(figsize=(1.0 * m + 4, 0.8 * m + 2.5))
    im = ax.imshow(shown, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(m), labels, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(m), labels, fontsize=7)
    for a in range(m):
        for b in range(m):
            if not np.isnan(shown[a, b]):
                ax.text(b, a, f"{shown[a, b]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(shown[a, b]) > 0.6 * vmax else "black")
    if directed:
        ax.set_xlabel("列(原因側)")
        ax.set_ylabel("行(結果側)")
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title(title, fontsize=9)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_model_csvs(out_dir, M, B, pairs, comps, n_label, typical=None, inst=None,
                     threshold=0.1):
    """CSV outputs for one model. Column names follow examples/analyze_ckpt.py where they overlap."""
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = component_labels(typical if typical is not None else comps, n_label)
    label_cols = ["source_high_tokens", "source_low_tokens", "target_high_tokens", "target_low_tokens"]
    base = ["rank", "relation_type", "source_feature", "target_feature"]

    write_csv(out_dir / "instantaneous_edges.csv", edge_rows(M, "instantaneous", labels, False),
              base + ["weight", "abs_weight"] + label_cols)
    delayed = []
    for lag, b in enumerate(B, start=1):
        delayed += edge_rows(b, "time_delayed_lag", labels, True, lag=lag)
    delayed.sort(key=lambda r: -r["abs_weight"])
    for rank, r in enumerate(delayed, start=1):
        r["rank"] = rank
    write_csv(out_dir / "time_delayed_edges_by_lag.csv", delayed,
              ["rank", "relation_type", "lag", "source_feature", "target_feature", "weight", "abs_weight"]
              + label_cols)

    m = M.shape[0]
    inst_abs = np.abs(M) * (1 - np.eye(m))
    delay_abs = np.max([np.abs(b) for b in B], axis=0)
    summary = []
    for f in range(m):
        summary.append({"feature": f,
                        "instant_in_abs": float(inst_abs[f, :].sum()),
                        "instant_out_abs": float(inst_abs[:, f].sum()),
                        "delayed_in_abs": float(delay_abs[f, :].sum()),
                        "delayed_out_abs": float(delay_abs[:, f].sum()),
                        "total_relation_abs": float(inst_abs[f, :].sum() + inst_abs[:, f].sum()
                                                    + delay_abs[f, :].sum() + delay_abs[:, f].sum()),
                        "high_tokens": labels[f]["high"], "low_tokens": labels[f]["low"]})
    summary.sort(key=lambda r: -r["total_relation_abs"])
    write_csv(out_dir / "feature_summary.csv", summary, list(summary[0].keys()))

    tokens = []
    for f, ends in enumerate(comps):
        for end in ("high", "low"):
            for rank, x in enumerate(ends[end], start=1):
                tokens.append({"feature": f, "end": end, "rank": rank, "value": x["value"],
                               "token": visible(x["token"]), "context": visible(x["context"])})
    write_csv(out_dir / "feature_tokens.csv", tokens,
              ["feature", "end", "rank", "value", "token", "context"])

    co = []
    for p in pairs:
        i, j = p["pair"]
        co.append({"feature_i": i, "feature_j": j, "label": p["label"],
                   "cooccur_raw": p["raw"], "cooccur_without_past": p["inst"],
                   "cooccur_implied_by_M": p.get("implied"), "M_ij": p["M_ij"], "M_ji": p["M_ji"],
                   "main_source": p.get("main_source"), "main_share": p.get("main_share"),
                   "i_high_tokens": labels[i]["high"], "i_low_tokens": labels[i]["low"],
                   "j_high_tokens": labels[j]["high"], "j_low_tokens": labels[j]["low"]})
    co.sort(key=lambda r: -abs(r["cooccur_without_past"]))
    write_csv(out_dir / "cooccurrence_pairs.csv", co, list(co[0].keys()))

    if typical is not None:
        order = ["順位", "種類", "原因の成分", "原因の語群", "→ 結果の語群", "結果の成分", "係数",
                 "(逆側)原因の語群", "(逆側)→ 結果の語群"]
        rel = relation_rows(M, typical, "instantaneous", threshold, 4)
        for b_lag in B:
            rel += relation_rows(b_lag, typical, "delayed", threshold, 4)
        rel.sort(key=lambda r: -r["係数"])
        for rank, r in enumerate(rel, start=1):
            r["順位"] = rank
        write_csv(out_dir / "relations_table.csv", rel, order)
        typ = [{"成分": f, "端": "一方" if end == "high" else "もう一方", "順位": k,
                "トークン": x["token"].strip() or repr(x["token"]), "平均値": x["mean"], "出現回数": x["count"]}
               for f, ends in enumerate(typical) for end in ("high", "low")
               for k, x in enumerate(ends[end], start=1)]
        write_csv(out_dir / "feature_typical_tokens.csv", typ, list(typ[0].keys()))
        plot_square(M, typical, "M(同じトークン内の因果)。行 ← 列", out_dir / "heatmap_M.png")
        plot_square(B[0], typical, "B(1つ前のトークンからの因果)。行 ← 列", out_dir / "heatmap_B.png",
                    diag_blank=False)
        if inst is not None:
            plot_square(inst, typical, "共起(過去の影響を除いた相関。対称なので向きは無い)",
                        out_dir / "heatmap_cooccurrence.png", directed=False)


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
                           config["model"], drop_punct=st.get("drop_punct", False),
                           exclude_sources=st.get("exclude_sources"))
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
        typical = describe_by_type(h_cur, rows[val_idx], meta, tokenizer, args.min_count, 15)

        name = Path(model_path).stem
        if args.csv:
            write_model_csvs(Path(args.run) / "screening" / f"cooccur{args.tag}" / name,
                             M, B, pairs, comps, args.label_tokens, typical, inst, args.edge_threshold)
        results[name] = {"typical": typical, "n_rows": int(len(val_idx)), "raw": raw.tolist(), "inst": inst.tolist(),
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
